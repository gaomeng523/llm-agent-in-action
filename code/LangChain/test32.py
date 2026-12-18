"""3.8 在 test31 的 Chroma 集合上对比三种向量检索策略。"""

import os
import sys
from pathlib import Path

from chromadb.errors import NotFoundError
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.embeddings.cache import CacheBackedEmbeddings
from langchain_core.stores import InMemoryStore
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APIStatusError

load_dotenv(override=True)

DB_DIR = Path(__file__).resolve().parents[1] / "chroma_db" / "test31"
QUESTION = "怎样让模型记住之前几轮的聊天内容，还能控制对话历史的长度？"

# 每次只改一个参数，观察三组结果的变化。
K = 3                   # 每种策略最多返回 3 块
FETCH_K = 8             # MMR 先取 8 个候选，再从中挑选
LAMBDA_MULT = 0.5       # 越接近 1 越重视与问题相关，越接近 0 越重视多样性
SCORE_THRESHOLD = 0.54  # 相关度下限，使用浮点数


def open_existing_store() -> Chroma:
    """打开已有集合。这里只查询，不加载 README、不切分、不写入文档。"""
    if not (DB_DIR / "chroma.sqlite3").is_file():
        raise SystemExit("找不到本地 Chroma 数据库，请先运行 test31.py。")
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key or not api_key.strip():
        raise SystemExit("请在 code/.env 中配置 SILICONFLOW_API_KEY。")

    # 使用和 test31 相同的模型，把问题映射到文档所在的向量空间。
    model = OpenAIEmbeddings(
        model="BAAI/bge-m3",
        base_url="https://api.siliconflow.cn/v1",
        api_key=api_key,
        check_embedding_ctx_length=False,
        request_timeout=30,
        max_retries=1,
    )
    # 本次进程中，相同问题的向量只计算一次，供三种检索和分数展示共用。
    embeddings = CacheBackedEmbeddings(
        underlying_embeddings=model,
        document_embedding_store=InMemoryStore(),
        query_embedding_store=InMemoryStore(),
    )
    try:
        store = Chroma(
            collection_name="readme_bge_m3",
            persist_directory=str(DB_DIR),
            embedding_function=embeddings,
            create_collection_if_not_exists=False,
        )
    except NotFoundError:
        raise SystemExit("找不到 readme_bge_m3 集合，请先运行 test31.py。") from None
    if not store.get(limit=1, include=[])["ids"]:
        raise SystemExit("集合中没有文档，请先运行 test31.py 完成入库。")
    return store


def compare_retrievers(store: Chroma, question: str) -> None:
    # 1. 相似度检索：按与问题的相似程度取前 k 块。这也是默认策略。
    similarity = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": K},
    )

    # 2. MMR 检索：候选既要与问题相关，也尽量少重复已选文档的内容。
    mmr = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": K, "fetch_k": FETCH_K, "lambda_mult": LAMBDA_MULT},
    )

    # 3. 阈值检索：先取前 k 块，再保留相关度 >= score_threshold 的文档。
    threshold = store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": K, "score_threshold": SCORE_THRESHOLD},
    )

    # invoke() 只返回 list[Document]。额外查一次本地库，用 ID 对照相关度。
    # test31 配置了 cosine，所以此处相关度 = 1 - 余弦距离。
    candidates = store.similarity_search_with_relevance_scores(question, k=max(K, FETCH_K))
    scores = {doc.id: score for doc, score in candidates}
    print(f"问题：{question}")
    print("候选块与问题的相关度（越大越相似）")
    for doc, score in candidates:
        print(f"  {doc.id}  {score:.4f}")

    experiments = [
        (f"相似度检索  k={K}", similarity),
        (f"MMR 检索  k={K}, fetch_k={FETCH_K}, lambda_mult={LAMBDA_MULT}", mmr),
        (f"阈值检索  k={K}, score_threshold={SCORE_THRESHOLD}", threshold),
    ]
    for title, retriever in experiments:
        docs = retriever.invoke(question)
        print(f"\n=== {title}  返回 {len(docs)} 块 ===")
        if not docs:
            print("没有符合条件的文档。可尝试改写问题或调整阈值。")
        for doc in docs:
            # 三组都展示与问题的相关度，MMR 还会额外考虑文档之间的相似度。
            print(f"\n{doc.id}  相关度 {scores[doc.id]:.4f}  起始位置 {doc.metadata['start_index']}")
            print(doc.page_content)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or QUESTION
    try:
        compare_retrievers(open_existing_store(), query)
    except APIConnectionError:
        raise SystemExit("无法连接硅基流动，请检查网络或代理后重试。") from None
    except APIStatusError as error:
        raise SystemExit(
            f"硅基流动请求失败（HTTP {error.status_code}），请检查密钥、模型或限额。"
        ) from None
