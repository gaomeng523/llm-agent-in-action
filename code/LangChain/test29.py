from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document

load_dotenv(override=True)

# documents = [
#     Document(
#         page_content="狗是忠实的伴侣",
#         metadata={"source":"pets-doc"},
#     ),
#     Document(
#         page_content="猫是独立的宠物",
#         metadata={"source":"pets-doc"},
#     )
# ]
#
# loader = PyPDFLoader(file_path="pets-doc.pdf")
# docs = loader.load()


readme_path = Path(__file__).resolve().parents[2] / "README.md"
loader = UnstructuredMarkdownLoader(readme_path, mode="elements")
docs = loader.load()

for doc in docs[:5]:
    print(doc.metadata.get("category"), "->", doc.page_content)
