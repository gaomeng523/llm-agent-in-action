from langchain_core.prompts import ChatPromptTemplate, few_shot_with_templates, FewShotChatMessagePromptTemplate

from LangChain.test19 import chat_prompt_template

examples = [
    {"text": "hi , what is your name?","output": "你好，你叫什么名字"},
    {"text": "hi , what is your age?","output": "你好，你多大了"},
]

examples_prompt_template = ChatPromptTemplate(
    [
        ("user","{text}"),
        ("ai","output"),
    ]
)

few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=examples_prompt_template,
)

ChatPromptTemplate(
    [
        ("system", "将文本从{language_from}翻译为{language_to}"),
        few_shot_prompt,
        ("user", "{text}")
    ]
)

print(chat_prompt_template.invoke(
    {
        "language_from": "英文",
        "language_to": "中文",
        "text": "hi , what is your favourite food?",
    }
))

