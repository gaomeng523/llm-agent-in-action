import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import OpenAIEmbeddings

load_dotenv(override=True)

# 1. 反义词示例集合（涵盖情绪、身高、精力、天气等不同语义维度）
examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
    {"input": "energetic", "output": "lethargic"},
    {"input": "sunny", "output": "gloomy"},
    {"input": "windy", "output": "calm"},
]

# 2. 单个示例的格式化模板
example_prompt = PromptTemplate.from_template("Input: {input}\nOutput: {output}")

# 3. 定义嵌入模型（使用硅基流动免费的 BAAI/bge-m3，兼容 OpenAIEmbeddings）
# 注意：连非 OpenAI 官方的兼容接口时，必须加 check_embedding_ctx_length=False
embeddings = OpenAIEmbeddings(
    model="BAAI/bge-m3",
    base_url="https://api.siliconflow.cn/v1",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    check_embedding_ctx_length=False,
)

# 4. 构建语义相似性示例选择器（自动把示例向量化存入 Chroma，每次挑最相似的 k=1 个）
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=embeddings,
    vectorstore_cls=Chroma,
    k=1,
)

# 5. 组装 FewShotPromptTemplate
similar_prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="给出每个输入的反义词：",
    suffix="Input: {adjective}\nOutput:",
    input_variables=["adjective"],
)

# 测试 1：输入 "worried"（担忧，属于情绪词 -> 会自动命中 happy/sad 示例！）
print("=== 测试情绪词 worried ===")
print(similar_prompt.invoke({"adjective": "worried"}).to_messages()[0].content)

# 测试 2：输入 "rainy"（下雨，属于天气词 -> 会自动命中 sunny/gloomy 或 windy/calm！）
print("\n=== 测试天气词 rainy ===")
print(similar_prompt.invoke({"adjective": "rainy"}).to_messages()[0].content)
