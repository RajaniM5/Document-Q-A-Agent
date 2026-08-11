from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(pdf_path: str) -> list[Document]:
    """Load a PDF into one LangChain Document per page.

    Each Document's metadata includes `source` (filename) and `page`
    (0-indexed page number), which the QA chain later uses for citations.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    loader = PyPDFLoader(str(path))
    pages = loader.load()

    for page in pages:
        page.metadata["source"] = path.name

    return pages
