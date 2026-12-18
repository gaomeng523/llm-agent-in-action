# 2026-12-18｜示例选择器、输出解析器与 RAG 文档检索

> **所属阶段**　阶段二（示例选择与输出解析）& 阶段三（3.5 ~ 3.8 文档加载、分割、向量存储与检索）
>
> **关联代码**　[code/LangChain/](../code/LangChain/) 下的 `test24.py` ~ `test32.py`

## 1. 今日学习内容概览

- 完成阶段二。用四种示例选择器动态挑选 Few-Shot 示例，再用四种输出解析器把模型回复转换成下游程序需要的数据类型。
- 用仓库的 README 做了一次 RAG 检索实验。从 Markdown 提取正文，递归分块，用硅基流动的 `BAAI/bge-m3` 生成向量，再写入本地 Chroma。
- 用同一个会话记忆问题对比三种检索策略。最有用的发现是，降低重复程度也可能让更偏题的内容入选。下一步要把检索到的原文交给 DeepSeek 生成带来源的回答。

## 2. 核心知识点总结

### 2.1 如何让 Few-Shot 提示词随输入变化

| 选择器 | 选择依据 | 这次怎么观察 |
| --- | --- | --- |
| `LengthBasedExampleSelector` | 按长度预算顺序选取示例 | 调低 `max_length`，观察反义词示例减少。默认按空格和换行估算词数，与模型的 Token 数有差别 |
| `SemanticSimilarityExampleSelector` | 找与输入向量最相近的示例 | 分别输入 `worried` 和 `rainy`，查看选中的一组反义词 |
| `MaxMarginalRelevanceExampleSelector` | 兼顾与输入的相关性和已选示例之间的差异 | 放入 `happy/sad`、`glad/upset` 两组近义示例，与普通相似度选择对照 |
| `NGramOverlapExampleSelector` | 按连续词组的重叠程度打分 | `threshold=-1.0` 保留全部，`0.0` 排除零分示例，`1.01` 排除全部 |

`test26.py` 和 `test32.py` 都使用 MMR。前者为提示词挑选示范答案，后者为用户问题挑选参考资料。

### 2.2 输出解析器决定下游拿到什么

- `StrOutputParser` 从模型消息中提取字符串，适合逐块显示回复。
- `PydanticOutputParser` 根据 `Joke` 模型解析并校验字段，返回可以用 `joke.setup` 访问的对象。
- `JsonOutputParser` 在本例中逐步产出 Python 字典，适合观察流式 JSON。传入 `pydantic_object=Joke` 可用于生成格式说明，需要运行时字段校验时使用 Pydantic 解析器。
- `CommaSeparatedListOutputParser` 把逗号分隔的编程语言名称解析为 `list[str]`。

我把 `parser.get_format_instructions()` 放进 `PromptTemplate` 的 `partial_variables`，让模型在生成前看到格式要求。随后用 `prompt | model | parser` 把提示、生成和解析串起来。

### 2.3 文档加载与分割怎样配合

`Document.page_content` 存正文，`metadata` 存来源、元素类别和位置等信息。对同一份 Markdown，`mode="elements"` 会保留标题、列表项、代码块和表格等独立元素，`mode="single"` 会把解析出的文本合成一个 `Document`。

`split_documents()` 分别处理每个输入文档。为了直接观察跨段落的分块和重叠，我用 `single` 加载全文。递归分割器依次尝试空行、换行、空格和单个字符，再把相邻的小片段合并到长度预算内。

下面的数据来自 [Day 3 结束时的 README](https://github.com/gaomeng523/llm-agent-in-action/blob/c173224/README.md)。当时按元素加载得到 23 个元素，整体加载得到 2,091 个字符。

| 每块字符上限 | 目标重叠字符数 | 块数 | 各块长度之和（含重复） |
| ---: | ---: | ---: | ---: |
| 400 | 0 | 8 | 2,075 |
| 200 | 0 | 13 | 2,067 |
| 200 | 40 | 15 | 2,263 |

最后一组中，第 8 块覆盖 `[1038, 1215)`，第 9 块覆盖 `[1183, 1341)`。两块共有 `1215 - 1183 = 32` 个字符，恰好保留了完整的 Output Parsers 学习项。**重叠 40 是目标，实际重叠也可能为 0。** 分割器默认清理块首尾的空白，这也解释了前两组总字符数略少于正文。

### 2.4 从文本向量到 Chroma

1. 写入时，`add_documents()` 通过 `embed_documents()` 把 15 块正文转换成 15 条 1,024 维稠密向量。Chroma 将 ID、文本、向量和元数据关联保存在 `readme_bge_m3` 集合里。
2. 再次运行时，脚本按固定 ID 比较正文和元数据。原文没变时复用已有记录。本次第二次运行复用了全部 15 条向量。
3. 查询时，`embed_query()` 用同一模型生成问题向量。Chroma 按余弦距离寻找相近的记录，再返回可供阅读的文档。

两个 `chunk_size` 的单位不同。分割器中的 `200` 配合 `len` 表示每块最多 200 个字符，向量模型中的 `8` 表示每批请求最多发送 8 条文本。

### 2.5 三种检索策略的实测取舍

> 怎样让模型记住之前几轮的聊天内容，还能控制对话历史的长度？

用同一个问题向量查询同一个集合，三种策略都设 `k=3`。表中用 ID 末三位标识文本块。

| 策略 | 配置 | 本次返回 | 观察 |
| --- | --- | --- | --- |
| `similarity` | 取相关度最高的 3 块 | 014、008、005 | 前两块都谈会话记忆，第三块是学习路线概览 |
| `mmr` | `fetch_k=8`，`lambda_mult=0.5` | 014、006、001 | 减少了重复，也引入了工具调用和仓库简介 |
| `similarity_score_threshold` | `score_threshold=0.54` | 014、008 | 两块都包含与历史消息管理有关的 API |

MMR 先选最相关的块，之后同时考虑候选块与问题的相似度，以及它与已选块的最大相似度。`lambda_mult` 越接近 1，越重视问题相关性。`fetch_k` 决定可供比较的候选数。

这次前三块的相关度分别为 `0.5593`、`0.5514`、`0.5006`。阈值模式先取前 k 块，再保留相关度大于等于阈值的块。设为 `0.54` 就保留了前两块，调到 `0.8` 则会全部被过滤。对这个具体问题，我会优先选阈值检索，再检查返回的原文能否支持回答。

## 3. 代码实践与关键片段

| 练习 | 主要内容 |
| --- | --- |
| [test24.py](../code/LangChain/test24.py) · [test25.py](../code/LangChain/test25.py) | 按长度预算和语义相似度选择示例 |
| [test26.py](../code/LangChain/test26.py) · [test27.py](../code/LangChain/test27.py) | MMR 多样性与 N-gram 重叠阈值 |
| [test28.py](../code/LangChain/test28.py) | 用 DeepSeek 比较字符串、Pydantic、JSON 和列表解析 |
| [test29.py](../code/LangChain/test29.py) · [test30.py](../code/LangChain/test30.py) | 查看 Markdown 元素、分割区间和实际重叠内容 |
| [test31.py](../code/LangChain/test31.py) | 建立并同步本地 Chroma 集合，查看向量维度和检索距离 |
| [test32.py](../code/LangChain/test32.py) | 复用集合和问题向量，对比三种检索策略 |

在 `code/` 目录下按 [.env.example](../code/.env.example) 配置本地 `.env`。下面的建库和检索练习需要 `SILICONFLOW_API_KEY`。先运行 `test31.py`，之后可以直接用 `test32.py` 尝试不同问题。

```powershell
uv run LangChain/test30.py
uv run LangChain/test31.py
uv run LangChain/test32.py "如何保留会话记忆并限制历史消息长度？"
```

在 `code/LangChain/` 目录中复用本次练习的函数，可以写出最短的阈值检索示例。

```python
from test32 import open_existing_store

store = open_existing_store()
retriever = store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.54},
)
docs = retriever.invoke("怎样让模型记住之前几轮的聊天内容，还能控制对话历史的长度？")
if not docs:
    print("知识库中没有找到足够相关的内容。")
for doc in docs:
    print(doc.id, doc.metadata["start_index"], doc.page_content)
```

## 4. 踩坑记录与思考心得

- **导包和工作目录**。手动创建文档要从 `langchain_core.documents` 导入 `Document`。用 `Path(__file__).resolve().parents[2]` 定位仓库根目录，可以避免切换运行目录后找不到 README。
- **兼容接口**。对话模型使用 DeepSeek。向量化时给 `OpenAIEmbeddings` 显式设置硅基流动地址、密钥和 `check_embedding_ctx_length=False`，让服务端接收原始文本。
- **分数方向**。当前 Chroma 集合使用余弦距离。`similarity_search_with_score()` 返回距离，越小越接近。`similarity_search_with_relevance_scores()` 返回的相关度为 `1 - 距离`，越大越接近。`retriever.invoke()` 只返回文档，练习中额外按 ID 对照分数。MMR 旁边显示的仍是与问题的相关度。
- **实验可复现性**。README 也是实验数据。补上 Day 4 打卡后，相同的 `200/40` 配置实测得到 14 块。README 改动后需要重新运行 `test31.py` 同步本地集合，分块编号和检索分数也可能变化。

## 5. 待深入问题 & 明日计划

- [ ] 用 LCEL 串联检索器、文档格式化函数、`ChatPromptTemplate`、DeepSeek 和 `StrOutputParser`。
- [ ] 在回答中保留来源路径与起始位置。检索结果为空时，明确说明知识库里没有足够依据。
- [ ] 选取具体知识点、跨主题总结和库外问题各一个，比较调整 `k`、`lambda_mult` 和阈值前后的结果。
