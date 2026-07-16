#!/usr/bin/env python3
"""
Run this AFTER setting your API key to produce the real numbers for
README.md Part D (Cost, With Numbers). Not fabricated — this hits your
live provider and reports what actually happened.

Usage:
    export GROQ_API_KEY=...     # or OPENAI_API_KEY / ANTHROPIC_API_KEY
    python evals/measure_cost.py
"""

import os
import sys
import statistics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rag import answer_question  # noqa: E402

QUERIES = [
    "Which colleges offer an MBA, and what do they cost?",
    "I scored 78% and have a budget of 1.5 lakh/year, which engineering colleges can I consider?",
    "List the government colleges that have hostel facilities.",
    "What's the average placement package at North Ridge Institute of Technology?",
    "Does Ganga Valley University offer a PhD in Physics?",
    "Which colleges offer scholarships for students from low-income families?",
    "Which college is best for me? I have 1 lakh per semester.",
    "What are the fees at Char Dham Pharmacy College?",
    "Which colleges have a NAAC A++ grade?",
    "Is there a diploma-only college in this dataset?",
]

# Update to match the priced model you actually run with — check the
# provider's current rate card before submitting, these move often.
PRICE_PER_1M_INPUT_USD = {
    "gpt-4o-mini": 0.15,
    "claude-haiku-4-5-20251001": 1.00,
    "llama-3.3-70b-versatile": 0.59,   # Groq — verify at console.groq.com/pricing
    "llama-3.1-8b-instant": 0.05,      # Groq's cheapest/fastest — good default to try
}
PRICE_PER_1M_OUTPUT_USD = {
    "gpt-4o-mini": 0.60,
    "claude-haiku-4-5-20251001": 5.00,
    "llama-3.3-70b-versatile": 0.79,
    "llama-3.1-8b-instant": 0.08,
}
USD_TO_INR = 87.0  # update to the day's rate when you report this


def main():
    in_toks, out_toks, latencies = [], [], []
    model = None
    for q in QUERIES:
        r = answer_question(q)
        in_toks.append(r.llm.input_tokens)
        out_toks.append(r.llm.output_tokens)
        latencies.append(r.llm.latency_s)
        model = r.llm.model
        print(f"  {q[:60]:60s} in={r.llm.input_tokens:4d} out={r.llm.output_tokens:3d} "
              f"lat={r.llm.latency_s:.2f}s")

    avg_in = statistics.mean(in_toks)
    avg_out = statistics.mean(out_toks)
    avg_lat = statistics.mean(latencies)

    price_in = PRICE_PER_1M_INPUT_USD.get(model)
    price_out = PRICE_PER_1M_OUTPUT_USD.get(model)

    print("\n--- Summary (paste into README Part D) ---")
    print(f"Model: {model}")
    print(f"Avg input tokens/query:  {avg_in:.0f}")
    print(f"Avg output tokens/query: {avg_out:.0f}")
    print(f"Avg latency/query:       {avg_lat:.2f}s")
    print("One-time embedding cost for the full dataset: ₹0 "
          "(TF-IDF retrieval is local, no embedding API call — see README)")

    if price_in and price_out:
        cost_usd_per_query = (avg_in / 1_000_000 * price_in) + (avg_out / 1_000_000 * price_out)
        cost_inr_per_1000 = cost_usd_per_query * 1000 * USD_TO_INR
        print(f"Cost per 1000 queries: ₹{cost_inr_per_1000:.2f} "
              f"(at ${price_in}/${price_out} per 1M in/out tokens, "
              f"₹{USD_TO_INR}/USD)")
    else:
        print("Add pricing for this model to PRICE_PER_1M_* to compute ₹/1000 queries.")


if __name__ == "__main__":
    main()
