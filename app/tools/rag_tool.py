# Import path helpers for flexible string/Path arguments.
from pathlib import Path

# Typing helpers for explicit signatures.
from typing import Union

# Build a retriever-backed tool object for agent tool calling.
from langchain_core.tools import Tool

# Persistent local Chroma vector store wrapper.
from langchain_chroma import Chroma

# OpenAI embedding model for semantic similarity search.
from langchain_openai import OpenAIEmbeddings

# Centralized project configuration values.
from app.config import OPENAI_API_KEY, VECTORSTORE_DIR


def get_vectorstore_retriever(
    persist_dir: Union[str, Path] = VECTORSTORE_DIR,
    k: int = 4,
):
    # Require API key because retrieval computes an embedding for each query.
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Set OPENAI_API_KEY to use RAG.")

    # Reuse the same embedding model used during ingestion for vector compatibility.
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)

    # Connect to the persisted Chroma collection created by document ingestion.
    vectorstore = Chroma(
        persist_directory=str(Path(persist_dir)),
        embedding_function=embedding,
    )

    # Return a retriever configured for top-k semantic chunk lookup.
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})


def get_rag_tool(
    persist_dir: Union[str, Path] = VECTORSTORE_DIR,
    k: int = 4,
):
    # Build the semantic retriever from the existing persisted vector store.
    retriever = get_vectorstore_retriever(persist_dir=persist_dir, k=k)

    # Connect to the same store directly so we can expose per-result scores.
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    vectorstore = Chroma(
        persist_directory=str(Path(persist_dir)),
        embedding_function=embedding,
    )

    # Format document chunks into a concise string the agent can cite.
    def _search_reports(query: str) -> str:
        # Keep retriever invocation to preserve agent-tool behavior and settings.
        _ = retriever.invoke(query)

        # Similarity retrieval with relevance scores in [0, 1] when supported.
        scored_docs = vectorstore.similarity_search_with_relevance_scores(query, k=k)

        if not scored_docs:
            return "No relevant report chunks found."

        parts: list[str] = []
        for index, (doc, score) in enumerate(scored_docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            content = doc.page_content.strip().replace("\n", " ")
            parts.append(
                f"[Chunk {index} | relevance_score={score:.4f} | source={source} | page={page}] {content}"
            )

        return "\n\n".join(parts)

    # Expose retrieval as an agent-callable tool with an intent-focused description.
    return Tool(
        name="search_business_reports",
        func=_search_reports,
        description=(
            "Search uploaded business reports (PDFs) for qualitative context, "
            "such as narrative explanations, reasons behind metric changes, "
            "campaign notes, and textual evidence that supports a business answer."
        ),
    )