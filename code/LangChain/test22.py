from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

load_dotenv(override=True)

# 组件1：聊天模型
model = init_chat_model("deepseek-chat", model_provider="deepseek")

example_prompt = PromptTemplate.from_template("Question: {question}\n{answer}")

# 创建示例集
examples = [
    {
        "question": "李白和杜甫，谁更长寿？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：李白享年多少岁？
        中间答案：李白享年61岁。
        后续问题：杜甫享年多少岁？
        中间答案：杜甫享年58岁。
        所以最终答案是：李白
        """,
    },
    {
        "question": "腾讯的创始人什么时候出生？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：腾讯的创始人是谁？
        中间答案：腾讯由马化腾等人创立。
        后续问题：马化腾什么时候出生？
        中间答案：马化腾出生于1971年10月29日。
        所以最终答案是：1971年10月29日
        """,
    },
    {
        "question": "《红楼梦》作者的祖父是谁？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：《红楼梦》的作者是谁？
        中间答案：《红楼梦》的作者是曹雪芹。
        后续问题：曹雪芹的祖父是谁？
        中间答案：曹雪芹的祖父是曹寅。
        所以最终答案是：曹寅
        """,
    },
    {
        "question": "珠穆朗玛峰和马里亚纳海沟的绝对高度差哪个数值更大（对比海拔与最深处水深）？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：珠穆朗玛峰的海拔是多少米？
        中间答案：珠穆朗玛峰海拔约为8848.86米。
        后续问题：马里亚纳海沟最深处水深是多少米？
        中间答案：马里亚纳海沟最深处（斐查兹海渊）水深约为11034米。
        所以最终答案是：马里亚纳海沟的最深处水深数值更大
        """,
    },
    {
        "question": "Python 语言的创始人毕业于哪所大学？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：Python 语言的创始人是谁？
        中间答案：Python 的创始人是吉多·范罗苏姆（Guido van Rossum）。
        后续问题：吉多·范罗苏姆毕业于哪所大学？
        中间答案：他毕业于阿姆斯特丹大学。
        所以最终答案是：阿姆斯特丹大学
        """,
    },
    {
        "question": "电影《盗梦空间》的导演和《阿凡达》的导演，谁出生得更早？",
        "answer": """
        是否需要后续问题：是的。
        后续问题：《盗梦空间》的导演是谁，哪一年出生？
        中间答案：《盗梦空间》的导演是克里斯托弗·诺兰，出生于1970年。
        后续问题：《阿凡达》的导演是谁，哪一年出生？
        中间答案：《阿凡达》的导演是詹姆斯·卡梅隆，出生于1954年。
        所以最终答案是：詹姆斯·卡梅隆（《阿凡达》的导演）
        """,
    },
]

few_shot_prompt = FewShotPromptTemplate(
    prefix="请严格仿照以下示例的推理步骤与固定格式（是否需要后续问题 / 后续问题 / 中间答案 / 所以最终答案是）来回答最后的问题：",
    examples=examples,
    example_prompt=example_prompt,
    suffix="Question: {input}",
    input_variables=["input"],

)
# print(few_shot_prompt.invoke({"input": "《教父》和《星球大战》的导演是不是来自同一个国家"}).to_string())

chain = few_shot_prompt | model

chain.invoke({"input": "《教父》和《星球大战》的导演是不是来自同一个国家"}).pretty_print()
