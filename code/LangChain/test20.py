from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langsmith import Client

# 1. 加载环境变量（包含 DEEPSEEK_API_KEY 和 LANGSMITH_API_KEY）
load_dotenv(override=True)

# 2. 从 LangChain Hub (https://smith.langchain.com/hub) 拉取高星提示词模板
# "hardkothari/prompt-maker" 是 Hub 上收藏量最高的【提示词优化生成器】模板：
# 只需给它一个粗略想法（lazy_prompt）和目标任务（task），它就会自动扩写成专业结构化 Prompt。
# 注意：这里不传 include_model=True，只拉取纯模板本身，方便拼接我们自己的 DeepSeek 模型！
client = Client()
prompt = client.pull_prompt("hardkothari/prompt-maker")

# 实用技巧：拉取别人的模板后，先打印 input_variables 看看需要传哪些变量名
print("模板所需输入变量:", prompt.input_variables)
print("-" * 50)

# 3. 定义本地使用的 DeepSeek 模型并组合成 LCEL 链
model = init_chat_model("deepseek-chat", model_provider="deepseek")
chain = prompt | model

# 4. 直接测试调用一次（把一句随手写的“懒人提示词”优化成专业 Prompt）
response = chain.invoke({
    "task": "用 Python 写一个支持超时重试的异步网页爬虫",
    "lazy_prompt": "你是 Python 专家，帮我写个爬虫代码，用中文回答并加上注释",
})
response.pretty_print()

# --- 如果想体验课件里的命令行交互循环，可以把下面这段取消注释 ---
# while True:
#     task = input("\n你的任务是什么？（输入 quit 退出）\n> ")
#     if task.strip().lower() == "quit":
#         break
#     lazy_prompt = input("你当前的简单提示词是什么？（输入 quit 退出）\n> ")
#     if lazy_prompt.strip().lower() == "quit":
#         break
#     chain.invoke({"task": task, "lazy_prompt": lazy_prompt}).pretty_print()
