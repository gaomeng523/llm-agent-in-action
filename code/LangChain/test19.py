from langchain_core.prompts import PromptTemplate, chat, ChatPromptTemplate
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


# prompt_template = PromptTemplate(
#     template="介绍{city}的历史",
#     input_variables = {"city"},
# )

# prompt_template = PromptTemplate.from_template("将文本从{language_from}翻译为{language_to}")
# print(prompt_template.invoke({"language_from": "英文" , "language_to" :"中文"}))


chat_prompt_template =  ChatPromptTemplate(
    [
        ("system", "将文本从{language_from}翻译为{language_to}"),
        ("user", "{text}")
    ]
)

# messages = chat_prompt_template.invoke(
#     {
#         "language_from": "英文",
#         "language_to": "中文",
#         "text": "hi , what is your name?"
#     }
# )

load_dotenv(override=True)

# 组件1：聊天模型
model = init_chat_model("deepseek-chat", model_provider="deepseek")

chain = chat_prompt_template | model
chain.invoke({
        "language_from": "英文",
        "language_to": "中文",
        "text": "hi , what is your name?"
}).pretty_print()
