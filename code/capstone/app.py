"""DocuMind chat CLI.

A minimal terminal interface over the conversational pipeline: it keeps
history across turns and prints the citations behind every answer.

    python -m capstone.app

Type 'reset' to clear the conversation or 'exit' / 'quit' to leave.
"""
from __future__ import annotations


def main() -> None:
    from .pipeline import DocuMind

    print("DocuMind - ask a question about your document collection.")
    print("Commands: 'reset' to clear history, 'exit' to quit.\n")

    bot = DocuMind()
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "reset":
            bot.reset()
            print("(history cleared)\n")
            continue

        result = bot.ask(question)
        print(f"\nDocuMind> {result['answer']}")
        if result["citations"]:
            print("Sources: " + "; ".join(result["citations"]))
        print()


if __name__ == "__main__":
    main()
