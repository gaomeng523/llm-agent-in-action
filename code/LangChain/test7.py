from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from typing_extensions import Annotated

from LangChain.test1 import message

load_dotenv(override=True)


@tool
def add(
    a: Annotated[int, ..., "第一个整数"],
    b: Annotated[int, ..., "第二个整数"],
) -> int:
    """两数相加"""
    return a + b


@tool
def multiply(
    a: Annotated[int, ..., "第一个整数"],
    b: Annotated[int, ..., "第二个整数"],
) -> int:
    """两数相乘"""
    return a * b


model = init_chat_model("deepseek-chat", model_provider="deepseek")

# 绑定工具
tools = [add, multiply]
model_with_tools = model.bind_tools(tools=tools , tool_choice="any")

# 测试调用
# print(model_with_tools.invoke("帮我算一下 3 加 5 等于多少？"))
# print(model_with_tools.invoke("3乘以5等于多少"))


message = [
    HumanMessage("2乘3等于多少?")
]
ai_msg = model_with_tools.invoke(message)
message.append(ai_msg)
for tool_call in ai_msg.tool_calls:
    selected_tool = {"add": add, "multiply": multiply}[tool_call["name"].lower()]
    tool_msg = selected_tool.invoke(tool_call)
    message.append(tool_msg)

print(message)
print(model.invoke(message))
# print(multiply.invoke(ai_msg.tool_calls[0]))

