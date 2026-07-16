#!/usr/bin/env python3
"""
Runs evals/eval_set.json against the live system and prints a pass rate.

Checks per case (all must pass for the case to pass):
  - answered flag matches expected_answered
  - if expected_citations_any is non-empty, at least one of those college_ids
    appears in the returned citations (we use "any" rather than exact-set
    because retrieval breadth can reasonably vary; what matters is that the
    right record was used)
  - every string in required_substrings appears in the answer text (case-insensitive)
  - every string in forbidden_substrings is absent from the answer text (case-insensitive)

Usage:
    python evals/run_evals.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rag import answer_question  # noqa: E402


def run_case(case: dict) -> tuple[bool, list[str]]:
    problems = []
    result = answer_question(case["question"])
    payload = result.payload
    answer_text = (payload.get("answer") or "").lower()

    if payload.get("answered") != case["expected_answered"]:
        problems.append(
            f"expected answered={case['expected_answered']}, got {payload.get('answered')}"
        )

    expected_any = case.get("expected_citations_any", [])
    if expected_any:
        cites = payload.get("citations", [])
        if not any(c in cites for c in expected_any):
            problems.append(
                f"expected at least one of {expected_any} in citations, got {cites}"
            )

    for s in case.get("required_substrings", []):
        if s.lower() not in answer_text:
            problems.append(f"required substring missing: {s!r}")

    for s in case.get("forbidden_substrings", []):
        if s.lower() in answer_text:
            problems.append(f"forbidden substring present: {s!r}")

    return (len(problems) == 0, problems)


def main():
    eval_path = os.path.join(os.path.dirname(__file__), "eval_set.json")
    with open(eval_path) as f:
        cases = json.load(f)

    passed = 0
    for case in cases:
        try:
            ok, problems = run_case(case)
        except Exception as e:  # noqa: BLE001
            ok, problems = False, [f"exception: {e}"]

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['id']}: {case['question']}")
        if not ok:
            for p in problems:
                print(f"         - {p}")
        if ok:
            passed += 1

    total = len(cases)
    print(f"\n{passed}/{total} passed ({passed / total:.0%})")


if __name__ == "__main__":
    main()
