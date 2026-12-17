from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, trim_messages

load_dotenv(override=True)

# 组件1：聊天模型
model = init_chat_model("deepseek-chat", model_provider="deepseek")

# 历史消息记录
messages = [
    SystemMessage(content="you're a good assistant"),
    HumanMessage(content="hi! I'm bob"),
    AIMessage(content="hi!"),
    HumanMessage(content="I like vanilla ice cream"),
    AIMessage(content="nice"),
    HumanMessage(content="whats 2 + 2"),
    AIMessage(content="4"),
    HumanMessage(content="thanks"),
    AIMessage(content="no problem!"),
    HumanMessage(content="having fun?"),
    AIMessage(content="yes!"),
    HumanMessage(content="What's my name?"),
]

# trim
# 使用 trim_messages 减少发送给模型的消息数量
trimmer = trim_messages(
    max_tokens=5,         # 最多保留 5 条消息
    strategy="last",
    token_counter=len,    # 直接用 len 数消息条数，不依赖具体大模型！
    include_system=True,
    allow_partial=False,
    start_on="human",
)
chain = trimmer | model

print(chain.invoke(messages))



