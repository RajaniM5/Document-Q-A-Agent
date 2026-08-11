# Document Q&A Agent

Upload a PDF, ask questions, get answers grounded only in that document — with page-level citations.

This is Phase 1: a plain LangChain RAG pipeline running as a CLI.

```
PDF → Document Loader → Text Splitter → Embeddings → Vector DB (Chroma) → Retriever → Claude → Answer + Citations
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your ANTHROPIC_API_KEY
```

## Usage

```bash
# 1. Ingest a PDF (splits, embeds, and stores it in Chroma)
python main.py ingest path/to/document.pdf

# 2. Ask a single question
python main.py ask "What is the termination clause?"

# 3. Or open an interactive chat session
python main.py chat
```

You can ingest multiple PDFs — they all land in the same vector store (`data/chroma_db/`), and questions are answered from whichever chunks are most relevant across all of them.

To start over, delete `data/chroma_db/` and re-ingest.

## How it works

| Stage | File | What it does |
|---|---|---|
| Document Loader | `src/loader.py` | `PyPDFLoader` reads the PDF into one `Document` per page |
| Text Splitter | `src/splitter.py` | `RecursiveCharacterTextSplitter` breaks pages into ~1000-char overlapping chunks |
| Embeddings | `src/vectorstore.py` | A local `sentence-transformers` model turns each chunk into a vector (free, no API key — Anthropic doesn't offer an embeddings endpoint) |
| Vector DB | `src/vectorstore.py` | Chroma stores chunks + vectors on disk in `data/chroma_db/` |
| Retriever | `src/qa_chain.py` | Given a question, fetches the top-k most similar chunks |
| Prompt template | `src/qa_chain.py` | Instructs Claude to answer *only* from the retrieved context |
| Structured output | `src/qa_chain.py` | `AnswerWithCitations` (Pydantic model) forces Claude to return `{found_in_document, answer, citations[]}` instead of free text, via `.with_structured_output()` |

Model is `claude-opus-5` by default (see `.env.example`) — swap to `claude-haiku-4-5` while developing to cut cost.

## Roadmap: LangGraph upgrade (Phase 2)

The current chain is a straight line: retrieve → answer. It has no way to notice when retrieval came back empty or off-topic, and no way to recover. The planned upgrade replaces the linear chain with a graph that can loop:

```
START
  ↓
Question
  ↓
Retrieve
  ↓
Grade Documents
  ↓
 ┌──────────────┐
 │  Relevant?    │
 └──────┬────────┘
    Yes │ No
        ↓        ↓
   Generate   Rewrite Query
        ↓         ↓
   Validate ←──────┘
        ↓
       END
```

- **Retrieve** — same retriever as Phase 1.
- **Grade Documents** — a cheap LLM call classifies whether the retrieved chunks actually address the question.
- **Rewrite Query** — if not relevant, an LLM rewrites the question (broader terms, different phrasing) and loops back to Retrieve.
- **Generate** — same structured-output answer step as Phase 1.
- **Validate** — a final check that the answer is actually supported by the cited chunks (catches hallucinated citations) before returning to the user.

This turns the pipeline from "hope retrieval worked" into a self-correcting agent, and is the natural next step once Phase 1 is working end-to-end.
