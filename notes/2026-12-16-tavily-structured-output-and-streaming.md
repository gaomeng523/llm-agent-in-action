# 2026-12-16｜联网搜索工具、结构化输出全姿势与异步流式传输

> **所属阶段**：阶段二（聊天模型核心能力 2.2 ~ 2.4）  
> **关联代码**：`code/LangChain/test8.py` ~ `code/LangChain/test15.py`

## 1. 今日学习内容概览
- 接入 `TavilySearch` 联网搜索工具，跑通大模型获取实时外部知识（如当日天气）的工具调用链路。
- 全面掌握 `with_structured_output()` 结构化输出的三种 Schema 定义方式、`include_raw=True`、`Union` 动态路由结构以及非结构化文本信息抽取防幻觉技巧。
- 打通「联网工具调用 + 结构化输出」组合实战。
- 理解同步阻塞 IO 与 `asyncio` 异步并发非阻塞 IO 的底层差异，掌握 `.stream()`、`.astream()` 以及在 LCEL 管道中编写自定义流式生成器切分输出块。

## 2. 核心知识点总结

### 2.1 内置第三方工具集成：`TavilySearch`（`test8.py`）
- 安装 `langchain-tavily` 并在 `.env` 中配置 `TAVILY_API_KEY`，即可开箱即用专为 LLM 优化的搜索引擎工具 `TavilySearch(max_results=4)`。
- 调用流程与自定义工具完全一致：模型识别实时问题 → 产出 `tool_calls` → `tool.invoke(tool_call)` 返回检索摘要 `ToolMessage` → 模型二次汇总回答。

### 2.2 结构化输出 `with_structured_output`（`test9.py` ~ `test12.py`）
当程序下游需要确定性的 JSON / 对象而非自由文本时，使用 `model.with_structured_output(schema)`：
1. **三种 Schema 定义方式**：
   - **Pydantic `BaseModel`**（最推荐，自带运行时字段校验与 `Field(description=...)` 描述）；
   - **`TypedDict` + `Annotated`**（轻量字典返回，无额外校验开销）；
   - **原生 `json_schema` 字典**（跨语言标准 JSON Schema 格式）。
2. **进阶技巧**：
   - `include_raw=True`：返回 `{"raw": AIMessage, "parsed": 对象, "parsing_error": None}`，方便排查解析异常或统计 Token 用量。
   - **`Union[Joke, Response]` 动态输出路由**（`test10.py`）：模型可根据用户提问自动选择最匹配的子类结构返回。
   - **信息抽取防幻觉法则**（`test11.py`）：所有抽取字段声明为 `Optional[...] = Field(default=None, description=...)`，并在 `SystemMessage` 中明确要求“未知属性返回 `null`”，防止模型强行编造缺失字段。
   - **工具 + 结构化组合**（`test12.py`）：前半程用 `bind_tools` 联网检索，后半程用 `with_structured_output(SearchResult)` 将检索结论规整为强类型对象。

### 2.3 异步协程与流式传输（`test13.py` ~ `test15.py`）
- **同步 vs 异步并发（`test14.py`）**：大模型网络请求属于典型的高耗时 IO 等待操作。使用 `async/await` + `asyncio.create_task()` 可在等待网络响应期间并发执行其他任务，显著提升高并发吞吐量。
- **流式输出（`test13.py`）**：
  - 同步流：`for chunk in model.stream(...)`（逐步产出 `AIMessageChunk`，支持用 `+` 拼接）；
  - 异步流：`async for chunk in model.astream(...)`。
- **LCEL 自定义流式生成器（`test15.py`）**：
  - 在管道 `chain = model | parser | split_into_list` 中接入接收 `Iterator[str]` 并使用 `yield` 产出的生成器函数，必须对输入迭代器逐块缓冲（如检测到中文句号 `。` 即立刻 `yield` 一句），才能保持端到端的真流式体验，而不会退化成等全文生成完才一次性返回。

## 3. 代码实践索引

| 文件 | 练习主题 |
| :--- | :--- |
| `code/LangChain/test8.py` | `TavilySearch` 联网搜索北京实时天气完整闭环 |
| `code/LangChain/test9.py` | `with_structured_output` 三种定义法（`BaseModel` / `TypedDict` / `json_schema`）与 `include_raw` |
| `code/LangChain/test10.py` | `Union[Joke, Response]` 多候选结构动态选择输出 |
| `code/LangChain/test11.py` | `Optional` 字段 + `SystemMessage` 非结构化人物信息抽取 |
| `code/LangChain/test12.py` | `TavilySearch` 联网搜索 + `SearchResult` 结构化输出组合实战 |
| `code/LangChain/test13.py` | 聊天模型 `.invoke()`、`.stream()` 与 `.astream()` 异步流式输出对比 |
| `code/LangChain/test14.py` | Python 同步阻塞 IO vs `asyncio.create_task` 异步并发实验 |
| `code/LangChain/test15.py` | LCEL 管道接入自定义生成器 `split_into_list` 实现按句号实时流式切分 |

## 4. 踩坑记录与思考心得
- **忘了 `load_dotenv()` 引发的 `401` 串号问题**：脚本顶部若漏调 `load_dotenv(override=True)`，`os.getenv("DEEPSEEK_API_KEY")` 为 `None`，`ChatOpenAI` 会回退读取系统环境里的旧 `OPENAI_API_KEY`，导致认证失败。
- **不同厂商对 `with_structured_output` 的底层协议差异**：`model_provider="openai"` 默认走 OpenAI 私有的 `json_schema` 接口，部分兼容厂商不支持；使用 `langchain-deepseek` 的 `model_provider="deepseek"` 时，底层默认自动采用兼容性更好的 `function_calling` 模式实现结构化输出。

## 5. 待深入问题 & 明日计划
- [ ] 学习第二章收尾小节：**使用 LangSmith 跟踪与调试 LLM 应用**（可视化查看每次调用的 Token、耗时与工具链路）
- [ ] 进入第三章核心组件（Components）：系统学习 **消息体系（`Messages`）**、**提示词模板（`PromptTemplate`）** 与 **少样本提示（Few-shot）**
