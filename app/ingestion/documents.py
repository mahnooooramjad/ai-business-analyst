# Import path utilities so callers can pass either strings or Path objects.
from pathlib import Path

# Remove and rebuild persisted vector-store files when dimensions are incompatible.
import shutil

# Import typing helpers for clear function signatures.
from typing import Optional, Union

# Import document type used by LangChain loaders/splitters.
from langchain_core.documents import Document

# Load PDF files into LangChain Document objects.
from langchain_community.document_loaders import PyPDFLoader

# Split long PDF text into smaller chunks for embedding/search.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Store and retrieve embedded chunks in a local Chroma vector store.
from langchain_chroma import Chroma

# Catch Chroma collection schema problems such as embedding-dimension mismatches.
from chromadb.errors import InvalidArgumentError

# Create OpenAI embeddings when a fake/test embedding is not provided.
from langchain_openai import OpenAIEmbeddings

# Reuse centralized settings so this file does not hardcode paths/secrets.
from app.config import OPENAI_API_KEY, VECTORSTORE_DIR


def load_pdf_documents(pdf_path: Union[str, Path]) -> list[Document]:
    # Normalize the path input to a Path object for consistent behavior.
    pdf_path = Path(pdf_path)

    # Ensure the PDF exists before trying to load it.
    if not pdf_path.exists():
        # Raise a clear error to make setup mistakes obvious.
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # Build a PDF loader for the provided file.
    loader = PyPDFLoader(str(pdf_path))

    # Load all pages as Document objects.
    documents = loader.load()

    # Return loaded page-level documents.
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    # Create a text splitter tuned for retrieval-friendly chunk sizes.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # Split the page-level documents into smaller chunk-level documents.
    chunks = splitter.split_documents(documents)

    # Return chunks ready for embedding/vector storage.
    return chunks


def _resolve_embedding(embedding: Optional[object] = None):
    # If caller supplies an embedding (for tests), use it directly.
    if embedding is not None:
        return embedding

    # If no embedding was provided, require an API key for OpenAI embeddings.
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. Provide a key or pass a test embedding object."
        )

    # Build default embedding model for production use.
    return OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)


def build_vector_store(
    chunks: list[Document],
    persist_dir: Union[str, Path] = VECTORSTORE_DIR,
    embedding: Optional[object] = None,
) -> Chroma:
    # Normalize path input to a Path object.
    persist_dir = Path(persist_dir)

    # Ensure the target directory exists before writing vector data.
    persist_dir.mkdir(parents=True, exist_ok=True)

    # Block empty ingestions to avoid creating a useless vector store.
    if not chunks:
        raise ValueError("No text chunks were produced from the PDF.")

    # Resolve embedding implementation (real or test/fake).
    embedding_model = _resolve_embedding(embedding)

    # Write embedded chunks into a persistent local Chroma collection.
    # If this directory was created earlier with a different embedding size,
    # Chroma will reject the new vectors. In that case, rebuild the persisted
    # store so the current embedding model defines the collection schema.
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=str(persist_dir),
        )
    except InvalidArgumentError as error:
        # Only rebuild automatically for the specific mismatch caused by
        # reusing a vector store created with a different embedding model.
        if "dimension" not in str(error).lower():
            raise

        # Remove the incompatible persisted store and recreate the directory.
        shutil.rmtree(persist_dir, ignore_errors=True)
        persist_dir.mkdir(parents=True, exist_ok=True)

        # Retry once against a clean directory using the current embeddings.
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=str(persist_dir),
        )

    # Return the vector store object so callers can query immediately.
    return vector_store


def ingest_pdf_to_chroma(
    pdf_path: Union[str, Path],
    persist_dir: Union[str, Path] = VECTORSTORE_DIR,
    embedding: Optional[object] = None,
) -> Chroma:
    # Load raw page documents from the PDF file.
    documents = load_pdf_documents(pdf_path)

    # Split pages into retrieval-friendly chunks.
    chunks = split_documents(documents)

    # Build and persist the Chroma vector store from chunks.
    vector_store = build_vector_store(chunks, persist_dir=persist_dir, embedding=embedding)

    # Return the built vector store to the caller.
    return vector_store
