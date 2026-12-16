import os
from typing import Optional, List, TypedDict, Annotated, Union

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

class Joke(TypedDict):
    """给用户讲的一个笑话"""
    setup: Annotated[str,...,"这个笑话的开头"]
    punchline: Annotated[str, ... , "这个笑话的开头"]
    reating: Annotated[str, ... , "从1-10分，给这个笑话打分"]

class Response(BaseModel):
    """用以对话的方式进行回应"""
    content: str = Field(description="用于对用户查询的会话响应")

class FinalResponse(BaseModel):
    """最终回复，选择合适的输出结构"""
    final_output: Union[Joke , Response]

model_with_structured = model.with_structured_output(FinalResponse)
print(model_with_structured.invoke("讲一个关于跳舞的笑话"))
print(model_with_structured.invoke("你是谁"))

