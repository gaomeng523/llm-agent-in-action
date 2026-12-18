from dotenv import load_dotenv
from langchain_community.example_selectors import NGramOverlapExampleSelector
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

load_dotenv(override=True)

# 1. 英文翻译示例集合（NGram 重叠默认基于空格分词，对英文句子最直观）
examples = [
    {"input": "See Spot run.", "output": "看见 Spot 跑。"},
    {"input": "My dog barks.", "output": "我的狗在叫。"},
    {"input": "Spot can run.", "output": "Spot 可以跑。"},
]

# 2. 单个示例格式化模板
example_prompt = PromptTemplate.from_template("Input: {input}\nOutput: {output}")

# 3. 定义 NGram 重叠示例选择器
# threshold 阈值含义：
#   -1.0（默认）：按 n-gram 重叠得分从高到低排序，但不剔除任何示例
#    0.0       ：按重叠得分排序，并剔除与输入完全没有词汇重叠（得分为 0）的示例
#    > 1.0     ：排除所有示例
example_selector = NGramOverlapExampleSelector(
    examples=examples,
    example_prompt=example_prompt,
    threshold=-1.0,
)

dynamic_prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="给出每个输入句子的中文翻译：",
    suffix="Input: {sentence}\nOutput:",
    input_variables=["sentence"],
)

test_sentence = "Spot can run fast."

print("=== 1. threshold = -1.0（仅按重叠度降序排列，不排除任何示例）===")
print(dynamic_prompt.invoke({"sentence": test_sentence}).to_messages()[0].content)

print("\n=== 2. threshold = 0.0（自动剔除毫无词汇重叠的 'My dog barks.'）===")
example_selector.threshold = 0.0
print(dynamic_prompt.invoke({"sentence": test_sentence}).to_messages()[0].content)

print("\n=== 3. threshold = 1.01（大于 1.0，排除全部示例）===")
example_selector.threshold = 1.01
print(dynamic_prompt.invoke({"sentence": test_sentence}).to_messages()[0].content)
