import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

load_dotenv(override=True)  # 自动向上查找并读取 code/.env

# 1. 定义 DeepSeek 模型（通过 OpenAI 兼容协议接入）
model = ChatOpenAI(
    temperature=0,  # 采样温度
    max_tokens=10,  # 最大token数
    timeout=None,  # 超时时间
    max_retries=2, # 最大重试次数
    model="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

# 2. 定义消息列表
message = [
    # 系统提示消息
    SystemMessage(content="请补全一段故事，10个字以内"),
    # 用户消息
    HumanMessage(content="一只猫正在...."),
]

# 3. 定义输出解析器
parser = StrOutputParser()

# 4. 定义链
chain2 = model | parser
print(chain2.invoke(message))