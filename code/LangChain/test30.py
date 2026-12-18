"""3.6 文本分割器：用 README.md 观察块大小和相邻块的实际重叠。"""

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=True)


def split_readme(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # 每块最多容纳多少个字符
        chunk_overlap=chunk_overlap,  # 相邻块的目标重叠长度，实际可能更短
        length_function=len,          # 用 Python 的 len 计数，单位是字符
        separators=["\n\n", "\n", " ", ""],  # 默认顺序：段落、行、空格、单个字符
        add_start_index=True,         # 把每块在输入正文中的起始位置写入 metadata
    )
    chunks = splitter.split_documents(docs)
    lengths = [len(chunk.page_content) for chunk in chunks]
    print(
        f"chunk_size={chunk_size}, chunk_overlap={chunk_overlap} → "
        f"{len(chunks)} 块，共 {sum(lengths)} 个字符（含重复）"
    )
    return chunks


if __name__ == "__main__":
    # 1. 延续 test29。先加载为一篇完整正文，方便观察分割器如何选择边界。
    readme_path = Path(__file__).resolve().parents[2] / "README.md"
    docs = UnstructuredMarkdownLoader(readme_path, mode="single").load()
    print(f"加载后共 {len(docs)} 个 Document，正文 {len(docs[0].page_content)} 个字符")

    # 2. 每次只改变一个参数。每组都从同一份原文开始切分。
    print("\n=== 对比三组参数 ===")
    split_readme(docs, chunk_size=400, chunk_overlap=0)
    split_readme(docs, chunk_size=200, chunk_overlap=0)
    chunks = split_readme(docs, chunk_size=200, chunk_overlap=40)

    # 3. 分割前后的对象都是 Document。原来的 source 仍在，新增了 start_index。
    print("\n=== 最后一组的第一块 ===")
    print(chunks[0].metadata)
    print(chunks[0].page_content)

    # 4. 区间 [start, end) 和 Python 切片一样，包含 start，不包含 end。
    #    这里只加载了一个 Document，所以所有块的起点都相对于同一篇正文。
    print("\n=== 最后一组的实际重叠 ===")
    previous_end = 0
    for i, chunk in enumerate(chunks, start=1):
        text = chunk.page_content
        start = chunk.metadata["start_index"]
        end = start + len(text)
        overlap = max(0, previous_end - start)

        print(
            f"第 {i:2} 块 [{start:4}, {end:4})  长度 {len(text):3}  "
            f"与前一块重叠 {overlap:2}"
        )
        if overlap > 0:
            print(f"    重复文本 {text[:overlap]!r}")
        previous_end = end
