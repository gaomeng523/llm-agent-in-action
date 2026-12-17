from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableWithMessageHistory
from langgraph_sdk._sync import store

load_dotenv(override=True)

# 组件1：聊天模型
model = init_chat_model("deepseek-chat", model_provider="deepseek")

store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

with_history_message_model = RunnableWithMessageHistory(model , get_session_history)


config={"configurable":{"session_id" : "1"}}

with_history_message_model.invoke(
    [HumanMessage(content="我是小明，你好")],
    config = config,
).pretty_print()

with_history_message_model.invoke(
    [HumanMessage(content="你知道我是谁吗")],
    config = config,
).pretty_print()

 