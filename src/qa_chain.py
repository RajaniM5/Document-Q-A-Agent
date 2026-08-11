from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from pydantic import BaseModel, Field

from . import config
from .vectorstore import get_retriever


class Citation(BaseModel):
    source: str = Field(description="The PDF filename this citation is from")
    page: int = Field(description="The 1-indexed page number this citation is from")
    quote: str = Field(description="A short direct quote (<=25 words) from that page supporting the answer")


class AnswerWithCitations(BaseModel):
    found_in_document: bool = Field(
        description="Whether the answer was actually found in the provided document context"
    )
    answer: str = Field(description="The answer to the user's question, based only on the provided context")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Citations supporting the answer. Empty if found_in_document is false",
    )


SYSTEM_PROMPT = """You are a document question-answering assistant. Answer the \
user's question using ONLY the context excerpts below, taken from a PDF the \
user uploaded. Do not use outside knowledge, even if you know the answer.

If the context does not contain enough information to answer, set \
found_in_document to false and say so in the answer instead of guessing.

Cite the specific source and page number for every claim you make.

Context:
{context}"""


def _format_docs(docs: list[Document]) -> str:
    if not docs:
        return "(no relevant context found in the document)"
    parts = []
    for doc in docs:
        page = doc.metadata.get("page", 0) + 1  # PyPDFLoader pages are 0-indexed
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_chain(k: int = config.RETRIEVER_K) -> Runnable:
    retriever = get_retriever(k=k)
    llm = ChatAnthropic(model=config.CHAT_MODEL)
    structured_llm = llm.with_structured_output(AnswerWithCitations)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    return (
        RunnableParallel(
            context=retriever | _format_docs,
            question=RunnablePassthrough(),
        )
        | prompt
        | structured_llm
    )


def ask(question: str, k: int = config.RETRIEVER_K) -> AnswerWithCitations:
    chain = build_chain(k=k)
    return chain.invoke(question)
