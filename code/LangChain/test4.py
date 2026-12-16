from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(override=True)

model = init_chat_model("deepseek-chat", model_provider="deepseek")

print(model.invoke("你好，用一句话介绍你自己").content)
