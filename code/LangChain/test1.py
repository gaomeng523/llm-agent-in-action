import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI

load_dotenv(override=True)  # 自动向上查找并读取 code/.env

# 1. 定义 DeepSeek 模型（通过 OpenAI 兼容协议接入）
model = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

# 2. 定义消息列表
message = [
    # 系统提示消息
    SystemMessage(content="请帮我进行翻译，由英文翻译成中文!"),
    # 用户消息
    HumanMessage(content="hi!"),
]

# 3. 调用大模型
# result = model.invoke(message)
# print(result)

# 4. 定义输出解析器
parser = StrOutputParser()
# print(parser.invoke(result))

chain1 = RunnableSequence(first=model , last=parser)
print(chain1.invoke(message))


# 5. 定义链
chain2 = model | parser
print(chain2.invoke(message))