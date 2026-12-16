from typing import Iterator, List

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser

load_dotenv(override=True)

# 组件1：聊天模型
model = init_chat_model("deepseek-chat", model_provider="deepseek")
# 组件2：输出解析器（str）
parser = StrOutputParser()

def split_into_list(input: Iterator[str]) -> Iterator[List[str]]:
    buffer = ""
    for chunk in input:
        buffer += chunk
        while "。" in buffer:
            stop_index = buffer.index("。")
            yield [buffer[:stop_index].strip()]
            buffer = buffer[stop_index+1:]
    yield [buffer.strip()]


# 定义链
chain = model | parser |split_into_list

# 返回一个迭代器，产生的消息块
for chunk in chain.stream("写一段关于爱情的歌词，需要5句话,每句话用中文句号隔开"):
    # 使用 parser 后，chunk 直接就是 str（不再是 AIMessageChunk）
    print(chunk, end="|", flush=True)