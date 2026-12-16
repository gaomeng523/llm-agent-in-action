from langchain_core.messages import content
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


# 方法1
# def add(a: int, b: int) -> int:
#     """两数相加"""
#     return a + b
#
# add_tool = StructuredTool.from_function(func=add)
# print(add_tool.invoke({"a": 1, "b": 2}))

# 方法2
# def add(a: int, b: int) -> int:
#     return a + b
#
# add_tool = StructuredTool.from_function(
#     func=add,
#     name="add tool",
#     description="两数相加",
# )
# print(add_tool.invoke({"a": 1, "b": 2}))

# 方法3
class AddInput(BaseModel):
    a: int = Field(description="第一个整数")
    b: int = Field(description="第二个整数")


def add(a: int, b: int) -> tuple[str, list[int]]:
    nums = [a, b]
    content = f"{nums}相加的结果是{a + b}"
    return content, nums


add_tool = StructuredTool.from_function(
    func=add,
    name="add tool",
    description="两数相加",
    args_schema=AddInput,
    response_format="content_and_artifact"
)

print(add_tool.invoke({
    "name": "ADD",
    "args": {"a": 1, "b": 2},
    "type": "tool_call",
    "id": "111",
}
))

# print(add.invoke({"a": 1, "b": 2}))
# print(add.name)
# print(add.description)
# print(add.args)
