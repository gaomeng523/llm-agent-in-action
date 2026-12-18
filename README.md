# LLM Agent in Action｜LangChain & LangGraph 学习与实战记录

这里记录我从零系统学习 **LangChain (v1.0+)** 与 **LangGraph** 的每日学习总结、核心概念梳理以及配套实战代码。

---

## 📂 仓库目录结构

```text
.
├── README.md           # 学习路线总览与每日打卡索引表
├── notes/              # 每日学习总结与专题笔记（Markdown）
│   ├── TEMPLATE.md
│   ├── 2026-12-15-quickstart-models-and-tools.md
│   ├── 2026-12-16-tavily-structured-output-and-streaming.md
│   ├── 2026-12-17-langsmith-messages-prompts-and-fewshot.md
│   └── 2026-12-18-example-selectors-output-parsers-and-rag.md
└── code/               # 配套练习与实战代码（uv 项目）
    ├── .env.example    # 环境变量配置示例（真实密钥存于本地 .env）
    ├── pyproject.toml  # 项目依赖声明
    └── LangChain/      # LangChain 核心能力实战脚本（test1.py ~ test32.py）
```

---

## 🗺️ 五阶段学习路线与当前进度

- [x] **阶段一：大模型开发与框架认知**
  - LLM 与 Embedding 嵌入模型基础、传统线性链的局限、Agent vs Graph 范式选型、LangChain 包生态分层
- [x] **阶段二：LangChain 核心组件与 LCEL**
  - [x] `Runnable` 与管道符 `|`、`ChatModel` 定义与参数、`init_chat_model` 统一初始化
  - [x] 工具调用（`@tool`、`StructuredTool`、`bind_tools`、`TavilySearch` 联网检索）
  - [x] 结构化输出（`with_structured_output`：Pydantic / TypedDict / JSON Schema / `Union` / 多实体列表抽取）
  - [x] 流式传输与异步并发（`stream`、`astream`、`asyncio`、LCEL 自定义流式生成器）
  - [x] LangSmith 链路追踪、`Messages` 消息管理（会话记忆、`trim_messages`、`filter_messages`）
  - [x] `PromptTemplate` / `ChatPromptTemplate`、LangChain Hub 模板复用、Few-shot 少样本提示
  - [x] 四种示例选择器（长度、语义相似度、MMR、N-gram）与 `Output Parsers` 输出解析器
- [ ] **阶段三：RAG 检索增强生成全链路**
  - [x] 3.5 ~ 3.6 文档加载与递归文本分割，保留来源和文本块起始位置
  - [x] 3.7 使用硅基流动 `BAAI/bge-m3` 生成向量，写入本地 Chroma 并复用已有记录
  - [x] 3.8 使用 `as_retriever()` 对比相似度、MMR、相似度阈值三种检索策略
  - [ ] 将检索结果接入提示词模板和 DeepSeek，完成带来源的 RAG 问答
- [ ] **阶段四：LangChain v1 智能体开发**
  - `create_agent` 标准构建、Middleware 中间件拦截器、Agents 核心能力、MCP 协议集成、Multi-Agent 多智能体协作
- [ ] **阶段五：LangGraph 图编排与综合项目实战**
  - `State` / `Node` / `Edge` 图 API、常见工作流模式、Persistence 持久化（记忆、时间旅行、人机协同 HITL）、综合实战项目

---

## 📅 每日学习打卡记录

| 日期 | 阶段 / 主题 | 核心收获摘要 | 详细笔记 | 配套代码 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-15 | 阶段一 & 二：环境搭建、模型定义与自定义工具 | 配通 `uv` + `.env` + DeepSeek；掌握 `RunnableSequence` 与 `\|` 管道符、`init_chat_model`、`@tool` / `StructuredTool` 及 `bind_tools` 调用闭环 | [Day 1 笔记](notes/2026-12-15-quickstart-models-and-tools.md) | [test1 ~ test7](code/LangChain/) |
| 2026-12-16 | 阶段二：联网搜索、结构化输出与异步流式传输 | 接入 `TavilySearch` 实时检索；掌握 `with_structured_output` 三大定义法与防幻觉抽取；打通 `asyncio`、`stream`/`astream` 与 LCEL 流式分句生成器 | [Day 2 笔记](notes/2026-12-16-tavily-structured-output-and-streaming.md) | [test8 ~ test15](code/LangChain/) |
| 2026-12-17 | 阶段二：LangSmith、会话记忆、提示词模板与 Few-Shot | 配通 LangSmith 追踪；掌握 `RunnableWithMessageHistory`、`trim_messages`、`filter_messages`、LangChain Hub 模板拉取、Few-Shot 多跳推理及多实体列表抽取 | [Day 3 笔记](notes/2026-12-17-langsmith-messages-prompts-and-fewshot.md) | [test16 ~ test23](code/LangChain/) |
| 2026-12-18 | 阶段二 & 三：示例选择、输出解析与 RAG 检索 | 用 README 实践文档加载、递归分块、BGE-M3 向量化与 Chroma 持久化，对比相似度、MMR 和阈值检索 | [Day 4 笔记](notes/2026-12-18-example-selectors-output-parsers-and-rag.md) | [test24 ~ test32](code/LangChain/) |
