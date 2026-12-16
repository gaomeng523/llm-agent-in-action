# 2026-12-15｜环境搭建、模型初始化、LCEL 初探与自定义工具调用

> **所属阶段**：阶段一（框架认知）& 阶段二（聊天模型核心能力 2.1 ~ 2.2）  
> **关联代码**：`code/LangChain/test1.py` ~ `code/LangChain/test7.py`

## 1. 今日学习内容概览
- 完成 `uv` 虚拟环境（Python 3.12）与 `.env` 环境变量隔离配置，打通 DeepSeek 模型接入。
- 跑通首个 LangChain 对话流程，理解 `RunnableSequence` 与 LCEL 管道符 `|` 的等价关系。
- 掌握聊天模型两种初始化方式（`ChatOpenAI` 兼容接入 vs `init_chat_model` 统一入口）及核心超参数。
- 掌握自定义工具的两种方式（`@tool` 装饰器、`StructuredTool.from_function`）及 `bind_tools` 工具调用完整闭环。

## 2. 核心知识点总结

### 2.1 聊天模型定义与核心参数（`test1.py` ~ `test4.py`）
- **方式一：OpenAI 兼容协议接入（`ChatOpenAI`）**
  - 主流国产大模型（如 DeepSeek）兼容 OpenAI 接口格式，只需修改 `base_url="https://api.deepseek.com/v1"`、`api_key` 与 `model="deepseek-chat"` 即可复用。
  - 常用调优参数：`temperature`（采样随机性，`0` 最稳定）、`max_tokens`（限制最大输出长度）、`timeout`、`max_retries`。
- **方式二：统一初始化入口（`init_chat_model`）**
  - 导入路径注意复数：`from langchain.chat_models import init_chat_model`。
  - 安装专用集成包 `langchain-deepseek` 后，可直接通过 `init_chat_model("deepseek-chat", model_provider="deepseek")` 一行初始化，自动读取 `DEEPSEEK_API_KEY`。

### 2.2 LCEL 管道表达式初探（`test1.py`）
- LangChain 核心组件均实现了 `Runnable` 标准接口（统一提供 `.invoke()` / `.stream()` 等方法）。
- 管道操作符 `|` 本质上是对 `RunnableSequence` 的运算符重载：
  ```python
  # 以下两种写法完全等价
  chain1 = RunnableSequence(first=model, last=parser)
  chain2 = model | parser
  ```
- 配合 `StrOutputParser()` 可直接从模型返回的 `AIMessage` 中提取纯字符串 `content`。

### 2.3 自定义工具与 `bind_tools` 闭环（`test5.py` ~ `test7.py`）
1. **定义工具（Tool Definition）**：
   - **`@tool` 装饰器**：可结合 `Annotated[int, ..., "参数描述"]` 或 `@tool(args_schema=AddInput)`（Pydantic `BaseModel`）声明强类型参数Schema。
   - **`StructuredTool.from_function`**：支持更细粒度配置；当设置 `response_format="content_and_artifact"` 且传入 `ToolCall` 结构时，返回的 `ToolMessage` 会同时包含给大模型阅读的 `content` 文本和给下游代码使用的原始对象 `artifact`。
2. **工具调用闭环（Tool Calling Loop）**：
   - **重要认知**：大模型本身**不会**在云端执行本地 Python 函数，它只负责“决策并生成调用参数（`tool_calls`）”。
   - 标准四步闭环：`model.bind_tools(tools)` 绑定工具 → 模型首次 `invoke` 产出带 `tool_calls` 的 `AIMessage` → 本地匹配并执行工具得到 `ToolMessage` 追加进消息列表 → 携带完整上下文二次 `invoke` 模型生成最终自然语言回答。

## 3. 代码实践索引

| 文件 | 练习主题 |
| :--- | :--- |
| `code/LangChain/test1.py` | `ChatOpenAI` 接入、`SystemMessage`/`HumanMessage`、`RunnableSequence` 与 `model \| parser` |
| `code/LangChain/test2.py` | `temperature`、`max_tokens`、`max_retries` 等模型超参数实验 |
| `code/LangChain/test3.py` | `init_chat_model` 使用 `model_provider="openai"` 兼容接入 |
| `code/LangChain/test4.py` | `init_chat_model` 配合 `langchain-deepseek` 极简初始化 |
| `code/LangChain/test5.py` | `@tool` 装饰器 + Pydantic `args_schema` 自定义工具 |
| `code/LangChain/test6.py` | `StructuredTool.from_function` 与 `content_and_artifact` 双返回格式 |
| `code/LangChain/test7.py` | `bind_tools(tool_choice="any")` 多工具绑定、执行与结果回传闭环 |

## 4. 踩坑记录与思考心得
- **Windows 系统环境变量缓存与冲突坑**：修改 Windows 系统变量后未刷新父进程会导致 IDE 读不到新变量；同时全局 `OPENAI_API_KEY` 容易与多项目冲突。**最佳实践**：项目内使用 `.env` 文件配合 `load_dotenv(override=True)` 隔离管理密钥，并用 `.gitignore` 严格排除 `.env`。
- **IDE 自动导包陷阱**：
  - 写类型注解 `Tuple, List` 时，小心 PyCharm 误导成 `from ast import Tuple, List`（会报 `TypeError: type 'List' is not subscriptable`），Python 3.12 下推荐直接使用原生小写泛型 `tuple[str, list[int]]`。
  - 未接收返回值时，小心 IDE 自动生成 `from LangChain.test1 import model` 跨文件导入，导致导入时意外执行其他脚本。

## 5. 待深入问题 & 明日计划
- [x] 接入真实第三方联网工具（如 `TavilySearch`）完成实时信息问答
- [x] 学习聊天模型的结构化输出（`with_structured_output`）与流式传输（`stream` / `astream`）
