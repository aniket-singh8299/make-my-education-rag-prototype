#!/usr/bin/env python3
"""
Required interface (per Task Sheet §4):

    pip install -r requirements.txt
    export GROQ_API_KEY=...          # or OPENAI_API_KEY / ANTHROPIC_API_KEY, see README
    python answer.py "Which colleges offer an MBA, and what do they cost?"

Prints a single JSON object to stdout:
    {"answer": "...", "citations": ["C002", "C004"], "answered": true, "reason_if_unanswered": null}
"""

import sys
import json

from rag import answer_question


def main():
    if len(sys.argv) < 2:
        print(json.dumps({
            "answer": "",
            "citations": [],
            "answered": False,
            "reason_if_unanswered": "No question was provided. Usage: python answer.py \"<question>\"",
        }))
        sys.exit(1)

    question = sys.argv[1]
    result = answer_question(question)
    print(json.dumps(result.payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
