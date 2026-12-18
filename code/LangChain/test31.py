"""3.7 用硅基流动 BGE-M3 向量化 README，在本地 Chroma 中检索。"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APIStatusError

if __package__:
    from .test30 import split_readme
else:
    from test30 import split_readme

load_dotenv(override=True)

CODE_DIR = Path(__file__).resolve().parents[1]
DB_DIR = CODE_DIR / "chroma_db" / "test31"
QUESTION = "RAG 检索增强生成的流程包括哪些步骤？"


def load_chunks() -> list[Document]:
    # 1. 重用 test30 的最后一组参数。导入函数不会执行 test30 的对照实验。
    docs = UnstructuredMarkdownLoader(CODE_DIR.parent / "README.md", mode="single").load()
    chunks = split_readme(docs, chunk_size=200, chunk_overlap=40)
    if not chunks:
        raise SystemExit("README.md 没有可供向量化的正文。")
    return chunks


def open_store() -> Chroma:
    # 2. 使用硅基流动的 OpenAI 兼容接口，缺少密钥时不要回退到系统的 OpenAI 密钥。
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key or not api_key.strip():
        raise SystemExit("请在 code/.env 中配置 SILICONFLOW_API_KEY。")

    embeddings = OpenAIEmbeddings(
        model="BAAI/bge-m3",
        base_url="https://api.siliconflow.cn/v1",
        api_key=api_key,
        check_embedding_ctx_length=False,  # 发送文本字符串，交给服务端分词
        chunk_size=8,  # 每次请求最多发送 8 段文本，与 test30 的字符数上限不同
        request_timeout=30,
        max_retries=1,
    )

    # 3. 首次运行时创建集合，以后打开同一目录和集合就能复用向量。
    return Chroma(
        collection_name="readme_bge_m3",
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def sync_chunks(store: Chroma, chunks: list[Document]) -> None:
    # 4. 固定每个块的 ID。对这个小型 README，直接比较原文和元数据即可。
    current = {f"readme-{i:03d}": doc for i, doc in enumerate(chunks, start=1)}
    saved = store.get(include=["documents", "metadatas"])
    previous = {}
    for key, text, metadata in zip(saved["ids"], saved["documents"], saved["metadatas"]):
        previous[key] = (text, metadata)

    changed = []
    for key, doc in current.items():
        if previous.get(key) != (doc.page_content, doc.metadata):
            changed.append(key)

    # add_documents 内部调用 embed_documents，再把向量、原文、元数据一起写入。
    if changed:
        store.add_documents(documents=[current[key] for key in changed], ids=changed)

    # README 缩短时，只清理本练习中已经消失的块，保留其他 ID 的记录。
    stale = [key for key in previous if key.startswith("readme-") and key not in current]
    if stale:
        store.delete(ids=stale)
    reused = len(current) - len(changed)
    print(f"新增或更新 {len(changed)} 块，复用 {reused} 块，移除 {len(stale)} 块")


def main(question: str) -> None:
    chunks = load_chunks()
    store = open_store()
    sync_chunks(store, chunks)

    # 5. 从本地数据库读回第一条向量，避免为了展示而再次调用模型。
    sample = store.get(ids=["readme-001"], include=["embeddings"])
    vector = sample["embeddings"][0]
    print(f"\nChroma 目录 {DB_DIR}")
    print(f"库中记录数 {len(store.get(include=[])['ids'])}，每条向量 {len(vector)} 维")
    print("第一条向量的前 6 个数", [round(float(x), 5) for x in vector[:6]])

    # 6. 把问题传给同一个模型的 embed_query，按余弦距离从小到大取前 3 块。
    results = store.similarity_search_with_score(question, k=3)
    print(f"\n问题：{question}")
    for rank, (doc, distance) in enumerate(results, start=1):
        print(f"\n第 {rank} 名  {doc.id}  余弦距离 {distance:.4f}  相似度 {1 - distance:.4f}")
        print(f"来源 {Path(doc.metadata['source']).name}，起始位置 {doc.metadata['start_index']}")
        print(doc.page_content)


if __name__ == "__main__":
    # 可以直接运行，也可以在命令行中传入一个新问题。
    try:
        main(" ".join(sys.argv[1:]).strip() or QUESTION)
    except APIConnectionError:
        raise SystemExit("无法连接硅基流动，请检查网络或代理后重试。") from None
    except APIStatusError as error:
        # 不打印可能含有敏感信息的原始响应。
        raise SystemExit(
            f"硅基流动请求失败（HTTP {error.status_code}），请检查密钥、模型或限额。"
        ) from None
