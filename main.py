"""Document Q&A Agent — CLI entrypoint.

Usage:
    python main.py ingest path/to/document.pdf
    python main.py ask "What is the termination clause?"
    python main.py chat
"""

import argparse
import sys

from src import config, loader, splitter, vectorstore
from src.qa_chain import ask as ask_question


def cmd_ingest(args: argparse.Namespace) -> None:
    print(f"Loading {args.pdf_path} ...")
    pages = loader.load_pdf(args.pdf_path)
    print(f"  {len(pages)} page(s) loaded")

    print("Splitting into chunks ...")
    chunks = splitter.split_documents(pages)
    print(f"  {len(chunks)} chunk(s) created")

    print("Embedding and storing in Chroma (first run downloads the embedding model) ...")
    vectorstore.add_documents(chunks)
    total = vectorstore.collection_count()
    print(f"Done. Vector store now has {total} chunk(s) total.")


def _print_answer(result) -> None:
    print()
    if not result.found_in_document:
        print("Not found in the document.")
        print(result.answer)
        return

    print(result.answer)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f'  - {c.source}, p.{c.page}: "{c.quote}"')


def cmd_ask(args: argparse.Namespace) -> None:
    result = ask_question(args.question, k=args.k)
    _print_answer(result)


def cmd_chat(args: argparse.Namespace) -> None:
    print("Document Q&A chat. Type a question, or 'exit' to quit.\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        result = ask_question(question, k=args.k)
        _print_answer(result)
        print()


def main() -> None:
    if not config.ANTHROPIC_API_KEY:
        sys.exit(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    parser = argparse.ArgumentParser(description="Document Q&A Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load a PDF into the vector store")
    ingest_parser.add_argument("pdf_path", help="Path to the PDF file")
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", help="The question to ask")
    ask_parser.add_argument("-k", type=int, default=config.RETRIEVER_K, help="Number of chunks to retrieve")
    ask_parser.set_defaults(func=cmd_ask)

    chat_parser = subparsers.add_parser("chat", help="Interactive Q&A session")
    chat_parser.add_argument("-k", type=int, default=config.RETRIEVER_K, help="Number of chunks to retrieve")
    chat_parser.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
