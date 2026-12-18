import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.example_selectors import (
    MaxMarginalRelevanceExampleSelector,
    SemanticSimilarityExampleSelector,
)
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import OpenAIEmbeddings

load_dotenv(override=True)

# 1. 示例集合：特意放了两组意思非常接近的情绪词（happy/sad 和 glad/upset），方便观察 MMR 的“去重多样性”效果
examples = [
    {"input": "happy", "output": "sad"},
    {"input": "glad", "output": "upset"},
    {"input": "tall", "output": "short"},
    {"input": "energetic", "output": "lethargic"},
    {"input": "sunny", "output": "gloomy"},
    {"input": "windy", "output": "calm"},
]

example_prompt = PromptTemplate.from_template("Input: {input}\nOutput: {output}")

# 2. 定义硅基流动 BAAI/bge-m3 免费嵌入模型
embeddings = OpenAIEmbeddings(
    model="BAAI/bge-m3",
    base_url="https://api.siliconflow.cn/v1",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    check_embedding_ctx_length=False,
)

# 3. 构建 MMR（最大边际相关性）示例选择器：兼顾【相关性】与【多样性】
mmr_selector = MaxMarginalRelevanceExampleSelector.from_examples(
    examples=examples,
    embeddings=embeddings,
    vectorstore_cls=Chroma,
    k=2,
    fetch_k=6,  # 先初筛出前 6 个候选，再从中挑出既相关又不重复的 2 个
    collection_name="mmr_examples",
)

mmr_prompt = FewShotPromptTemplate(
    example_selector=mmr_selector,
    example_prompt=example_prompt,
    prefix="给出每个输入的反义词：",
    suffix="Input: {adjective}\nOutput:",
    input_variables=["adjective"],
)

# 4. 对比组：纯语义相似选择器（只看相似度分数，不管是否重复）
sim_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=embeddings,
    vectorstore_cls=Chroma,
    k=2,
    collection_name="sim_examples",
)

sim_prompt = FewShotPromptTemplate(
    example_selector=sim_selector,
    example_prompt=example_prompt,
    prefix="给出每个输入的反义词：",
    suffix="Input: {adjective}\nOutput:",
    input_variables=["adjective"],
)

print("=== 1. MMR 示例选择器结果（兼顾相关性 + 多样性去重）===")
print(mmr_prompt.invoke({"adjective": "worried"}).to_messages()[0].content)

print("\n=== 2. 对比：纯语义相似选择器结果（只挑最像的，容易扎堆重复）===")
print(sim_prompt.invoke({"adjective": "worried"}).to_messages()[0].content)
