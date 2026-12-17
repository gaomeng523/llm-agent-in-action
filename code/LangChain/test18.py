from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, filter_messages

# 历史消息记录
messages = [
    SystemMessage("你是一个聊天助手", id="1"),
    HumanMessage("示例输入", id="2"),
    AIMessage("示例输出", id="3"),
    HumanMessage("真实输入", id="4"),
    AIMessage("真实输出", id="5"),
]

# 按照类型筛选
print(filter_messages(include_types="human").invoke(messages))