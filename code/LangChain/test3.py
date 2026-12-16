import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(override=True)

model = init_chat_model(
    model="deepseek-chat",
    model_provider="openai",  # 走 OpenAI 兼容协议
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

print(model.invoke("你好，用一句话介绍你自己").content)