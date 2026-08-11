from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings

from . import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # Cached so the (relatively slow) model load only happens once per process.
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.CHROMA_PERSIST_DIR,
    )


def add_documents(chunks: list[Document]) -> int:
    """Embed and persist chunks. Returns the number of chunks added."""
    store = get_vectorstore()
    store.add_documents(chunks)
    return len(chunks)


def get_retriever(k: int = config.RETRIEVER_K) -> VectorStoreRetriever:
    store = get_vectorstore()
    return store.as_retriever(search_kwargs={"k": k})


def collection_count() -> int:
    return get_vectorstore()._collection.count()
