from dataclasses import Field

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# @tool
# def add(a: int, b: int) -> int:
#     """
#     :param a: 第一个整数
#     :param b: 第二个整数
#     :return:
#     """
#     return a + b

class AddInput(BaseModel):
    """两数相加"""
    a: int = Field(..., description="第一个整数")
    b: int = Field(... , description="第二个整数")

@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    return a + b
print(add.invoke({"a": 1, "b": 2}))
print(add.name)
print(add.description)
print(add.args)