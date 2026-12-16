import asyncio

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv(override=True)


model = init_chat_model("deepseek-chat", model_provider="deepseek")

# print(model.invoke("帮我写一篇关于春天的作文，要求一千字以内").content)

# for chunk in model.stream("帮我写一篇关于春天的作文，要求一千字以内"):
#     print(chunk.content , end="|" , flush=True)


# 异步流式输出
async def async_stream():
    print("==异步调用==")
    async for chunk in model.astream("帮我写一篇关于春天的作文，1000字"):
        print(chunk.content, end="|", flush=True)

asyncio.run(async_stream())