from langchain.embeddings import init_embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pathlib import Path
from langchain.tools import tool

splitter = MarkdownHeaderTextSplitter([("#", "section"), ("##", "subsection")])
chunks = []

for path in Path("data/policies").glob("*.md"):
    for chunk in splitter.split_text(path.read_text()):
        chunks.append(chunk)
        chunk.metadata = {"source": str(path)}

embeddings = init_embeddings("ollama:nomic-embed-text")
store = InMemoryVectorStore.from_documents(chunks, embeddings)

def search_policies_and_print(question: str, k: int = 2):
    hits = store.similarity_search_with_score(question, k=k)
    for doc, score in hits:
        print(
            f"Score: {score}, Source: {doc.metadata['source']}, line: {doc.page_content}"
        )
    return hits

@tool
def search_policies(query: str) -> str:
    """
    Search the company policy documents and return the most relevant excerpts.
    Use this for questions about policies such as refunds and returns.
    """
    hits = store.similarity_search_with_score(query, k=2)
    return "\n\n".join(
        f"[{doc.metadata['source']}]\n{doc.page_content}" for doc, _ in hits
    )
