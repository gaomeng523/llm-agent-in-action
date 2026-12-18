from typing import Optional
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import (
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv(override=True)

model = init_chat_model("deepseek-chat", model_provider="deepseek")


# 定义供 PydanticOutputParser / JsonOutputParser 共用的数据结构
class Joke(BaseModel):
    """给用户讲一个笑话。"""

    setup: str = Field(description="这个笑话的开头")
    punchline: str = Field(description="这个笑话的妙语")
    rating: Optional[int] = Field(default=None, description="从1到10分，给这个笑话评分")


# =====================================================================
# 1. StrOutputParser：将 AIMessage 提取为纯文本 str（支持流式）
# =====================================================================
print("=== 1. StrOutputParser（纯文本流式解析）===")
str_chain = model | StrOutputParser()
for chunk in str_chain.stream("写一首夏天的绝句，28字以内。"):
    print(chunk, end="|", flush=True)
print("\n")


# =====================================================================
# 2. PydanticOutputParser：将输出解析为强类型 Pydantic 实例对象
# 核心机制：通过 parser.get_format_instructions() 自动生成格式约束指令，
#          并用 partial_variables 预填进 PromptTemplate（调用时无需每次手传）
# =====================================================================
print("=== 2. PydanticOutputParser（返回 Pydantic Joke 对象）===")
pydantic_parser = PydanticOutputParser(pydantic_object=Joke)

pydantic_prompt = PromptTemplate(
    template="回答用户的请求。\n{format_instructions}\n{query}\n",
    input_variables=["query"],
    partial_variables={"format_instructions": pydantic_parser.get_format_instructions()},
)

pydantic_chain = pydantic_prompt | model | pydantic_parser
joke_obj = pydantic_chain.invoke({"query": "给我讲一个关于唱歌的笑话"})
print("返回类型:", type(joke_obj))
print("解析结果:", joke_obj)
print()


# =====================================================================
# 3. JsonOutputParser：将输出解析为原生 Python dict（天然支持增量流式解析）
# =====================================================================
print("=== 3. JsonOutputParser（返回 Python dict，支持流式逐字段拼装）===")
json_parser = JsonOutputParser(pydantic_object=Joke)

json_prompt = PromptTemplate(
    template="回答用户的请求。\n{format_instructions}\n{query}\n",
    input_variables=["query"],
    partial_variables={"format_instructions": json_parser.get_format_instructions()},
)

json_chain = json_prompt | model | json_parser
# 流式观察 JSON 字典是如何一点点被增量解析出来的
for partial_dict in json_chain.stream({"query": "给我讲一个关于程序员的笑话"}):
    print(partial_dict)
print()


# =====================================================================
# 4. CommaSeparatedListOutputParser：将逗号分隔文本解析为 Python list[str]
# =====================================================================
print("=== 4. CommaSeparatedListOutputParser（返回 list[str]）===")
csv_parser = CommaSeparatedListOutputParser()
csv_prompt = PromptTemplate(
    template="请列出 5 种常见的编程语言。\n{format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions": csv_parser.get_format_instructions()},
)
csv_chain = csv_prompt | model | csv_parser
lang_list = csv_chain.invoke({})
print("返回类型:", type(lang_list), "结果:", lang_list)
