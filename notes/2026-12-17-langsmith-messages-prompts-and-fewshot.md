# 2026-12-17｜LangSmith 追踪、会话记忆与消息管理、提示词模板与少样本提示

> **所属阶段**：阶段二（2.5 LangSmith + 第三章核心组件：Messages / PromptTemplate / Few-shot）  
> **关联代码**：`code/LangChain/test16.py` ~ `code/LangChain/test23.py`

## 1. 今日学习内容概览
- 完成 **LangSmith** 平台接入与环境变量配置，实现零代码侵入的 LLM 调用瀑布流与 Token 追踪。
- 深入学习 **消息体系（Messages）高级管理**：基于 `RunnableWithMessageHistory` 的多轮会话记忆、`trim_messages` 上下文窗口修剪、`filter_messages` 消息筛选。
- 掌握 **提示词模板（Prompt Templates）** 与 **LangChain Hub** 云端高星模板拉取复用。
- 掌握 **少样本提示（Few-Shot Prompting）**（`FewShotChatMessagePromptTemplate` 与 `FewShotPromptTemplate` 多跳推理）以及嵌套列表的多实体结构化抽取。

## 2. 核心知识点总结

### 2.1 LangSmith 链路可观测性
- 只需在 `.env` 中配置 `LANGSMITH_TRACING=true`、`LANGSMITH_API_KEY` 与 `LANGSMITH_PROJECT=langchain-learning`，并在脚本顶部执行 `load_dotenv(override=True)`，即可自动把所有 `Runnable` / 模型 / 工具调用链路实时上报到 LangSmith 控制台。
- 价值：直观排查多步链或工具调用中每一步的实际 Prompt 输入、输出、耗时瓶颈与 Token 消耗。

### 2.2 会话记忆与消息修剪/过滤（`test16.py` ~ `test18.py`）
1. **多轮对话记忆（`test16.py`）**：
   - 大模型本身无状态；使用 `RunnableWithMessageHistory(model, get_session_history)` 配合 `InMemoryChatMessageHistory()`，在调用时传入 `config={"configurable": {"session_id": "1"}}`，即可按会话 ID 隔离并自动维护多轮上下文。
2. **上下文窗口修剪 `trim_messages`（`test17.py`）**：
   - 防止长对话超出模型上下文限制或浪费 Token。核心参数：
     - `strategy="last"`（保留最新对话）、`include_system=True`（始终保留系统人设）、`start_on="human"`（确保裁剪后首条对话为用户消息）、`allow_partial=False`。
     - `token_counter`：非 OpenAI 模型（如 DeepSeek）可传 `len`（按消息条数裁剪）或 `count_tokens_approximately`（按近似 Token 数裁剪）。
3. **消息过滤 `filter_messages`（`test18.py`）**：
   - 支持按角色类型（如 `include_types="human"`）、消息 `id` 或 `name` 快速筛选/剔除历史消息。

### 2.3 提示词模板与 LangChain Hub（`test19.py` ~ `test20.py`）
- **`PromptTemplate` vs `ChatPromptTemplate`（`test19.py`）**：
  - `PromptTemplate` 生成单字符串；`ChatPromptTemplate([("system", "..."), ("user", "{text}")])` 生成结构化消息列表，更契合现代聊天模型。
  - 若需在模板指定位置动态插入历史消息列表，可使用 `MessagesPlaceholder("msgs")` 或 `("placeholder", "{msgs}")`。
- **LangChain Hub 模板复用（`test20.py`）**：
  - 通过 `from langsmith import Client` → `client.pull_prompt("hardkothari/prompt-maker")` 拉取社区沉淀的高星提示词模板。
  - 先通过 `prompt.input_variables` 查看所需变量名，再通过 `prompt | model` 接入本地模型运行。

### 2.4 少样本提示（Few-Shot）与多实体抽取（`test21.py` ~ `test23.py`）
- **`FewShotChatMessagePromptTemplate`（`test21.py`）**：把示例集组装为多轮 `("user", "{text}")` + `("ai", "{output}")` 对话消息嵌入主模板，引导模型模仿语气与翻译风格。
- **`FewShotPromptTemplate` 自问自答多跳推理（`test22.py`）**：通过拆解“是否需要后续问题 → 后续问题 → 中间答案 → 所以最终答案是”示例，引导模型分步推理复杂问题。
- **一对多嵌套结构化抽取（`test23.py`）**：在单个 `Person` 模型外包一层容器模型 `class Data(BaseModel): people: List[Person]`，即可从一段自然语言（如篮球比赛解说）中同时提取多个人物的结构化信息。

## 3. 代码实践索引

| 文件 | 练习主题 |
| :--- | :--- |
| `code/LangChain/test16.py` | `RunnableWithMessageHistory` + `InMemoryChatMessageHistory` 多轮会话记忆 |
| `code/LangChain/test17.py` | `trim_messages` 按条数/Token 修剪历史消息并串联 `trimmer \| model` |
| `code/LangChain/test18.py` | `filter_messages` 按消息类型筛选历史记录 |
| `code/LangChain/test19.py` | `PromptTemplate` 与 `ChatPromptTemplate` 参数化翻译链 |
| `code/LangChain/test20.py` | 从 LangChain Hub 拉取 `hardkothari/prompt-maker` 提示词优化器实战 |
| `code/LangChain/test21.py` | `FewShotChatMessagePromptTemplate` 聊天少样本提示模板构造 |
| `code/LangChain/test22.py` | `FewShotPromptTemplate` 多跳追问（Self-Ask）推理与 `prefix` 格式约束 |
| `code/LangChain/test23.py` | 嵌套 Pydantic `Data(people: List[Person])` 多实体信息抽取 |

## 4. 踩坑记录与思考心得
- **`trim_messages` 传 `token_counter=model` 报 `NotImplementedError`**：`ChatDeepSeek` 复用的本地计费器仅写死了 `gpt-*` 等模型名，遇到 `deepseek-chat` 会抛异常；改用 `token_counter=len`（按条数）或 `count_tokens_approximately` 即可完美兼容所有厂商模型。
- **元组列表漏写逗号报 `'tuple' object is not callable`**：在 `ChatPromptTemplate([ ("system", "..."), ("user", "...") ])` 中，若第一行元组末尾漏写逗号，Python 会把相连的 `(...) (...)` 误解析为函数调用。
- **现代 ChatModel 做 Few-Shot 必须加 `prefix` 明确指令**：`FewShotPromptTemplate` 拼出的是单条纯文本，DeepSeek-V3 等强对话微调模型若没有 `prefix` 明确要求“严格仿照示例格式输出”，容易把示例当普通背景阅读并用默认 Markdown 风格作答。
- **LangChain Hub 拉取模板注意 `include_model`**：不传 `include_model=True`（默认只拉取纯模板），才能自由拼接本地配置的 DeepSeek 模型，避免拉下原作者绑定的 OpenAI 模型引发报错。

## 5. 待深入问题 & 明日计划
- [ ] 学习第三章 `Output Parsers`（输出解析器）与语义相似度示例选择器（`SemanticSimilarityExampleSelector`）
- [ ] 开启 **阶段三：RAG 数据链路**（Document Loaders 文档加载 → Text Splitters 文本分割 → 文本向量与向量存储 → Retrievers 检索器）
