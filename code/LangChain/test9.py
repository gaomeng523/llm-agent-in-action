import os
from typing import Optional, List, TypedDict, Annotated

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

load_dotenv(override=True)

model = init_chat_model(
    model="deepseek-chat",
    model_provider="openai",  # 走 OpenAI 兼容协议
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

# class Joke(BaseModel):
#     """给用户讲的笑话"""
#     setup: str = Field(description="这个笑话的开头")
#     punchline: str = Field(description=)
#     reating: Optional[int] = Field(default=None , description="从1-10分，给这个笑话打分")
#
# class Data(BaseModel):
#     """获取关于笑话的数据列表"""
#     jokes: List[Joke]

# class Joke(TypedDict):
#     """给用户讲的一个笑话"""
#     setup: Annotated[str,...,"这个笑话的开头"]
#     punchline: Annotated[str, ... , "这个笑话的开头"]
#     reating: Annotated[str, ... , "从1-10分，给这个笑话打分"]
#
# # model_with_structured = model.with_structured_output(Joke)
# # print(model_with_structured.invoke("讲一个关于跳舞的笑话"))
#
# model_with_structured = model.with_structured_output(Joke , include_raw=True)
# print(model_with_structured.invoke("讲一个关于跳舞的笑话"))

json_schema = {
    "title": "joke",
    "description": "给用户讲一个笑话。",
    "type": "object",
    "properties": {
        "setup": {
            "type": "string",
            "description": "这个笑话的开头",
        },
        "punchline": {
            "type": "string",
            "description": "这个笑话的妙语",
        },
        "rating": {
            "type": "integer",
            "description": "从1到10分，给这个笑话评分",
            "default": None,
        },
    },
    "required": ["setup", "punchline"],
}

model_with_structured = model.with_structured_output(json_schema)
print(model_with_structured.invoke("讲一个关于跳舞的笑话"))


