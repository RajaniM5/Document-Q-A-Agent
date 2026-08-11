from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def split_documents(documents: list[Document]) -> list[Document]:
    """Split page-level Documents into smaller overlapping chunks for embedding.

    RecursiveCharacterTextSplitter tries to break on paragraph/sentence
    boundaries first, falling back to hard character splits only when a
    chunk still doesn't fit — this keeps most chunks semantically coherent.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks
