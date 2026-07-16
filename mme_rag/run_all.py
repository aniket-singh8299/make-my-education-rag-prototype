#!/usr/bin/env python3
"""Regenerates answers.md for the seven published questions in one command."""

import json
from rag import answer_question

QUESTIONS = [
    "I scored 78% and have a budget of ₹1.5 lakh/year — which engineering colleges can I consider?",
    "Which colleges offer an MBA, and what do they cost?",
    "List the government colleges that have hostel facilities.",
    "What's the average placement package at North Ridge Institute of Technology?",
    "Does Ganga Valley University offer a PhD in Physics?",
    "Which colleges offer scholarships for students from low-income families?",
    "Which college is best for me? I have ₹1 lakh per semester.",
]


def main():
    lines = ["# answers.md\n", "Verbatim output of `answer.py` for the seven published questions.\n"]
    for i, q in enumerate(QUESTIONS, 1):
        result = answer_question(q)
        lines.append(f"\n## {i}. {q}\n")
        lines.append("```json")
        lines.append(json.dumps(result.payload, ensure_ascii=False, indent=2))
        lines.append("```")

    with open("answers.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote answers.md with {len(QUESTIONS)} answers.")


if __name__ == "__main__":
    main()
