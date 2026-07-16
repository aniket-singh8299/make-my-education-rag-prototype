# Make My Education — College RAG Prototype

Applied AI Engineer take-home. Answers natural-language questions about the 15-college
sample dataset, grounded in the data, with citations.

## Quickstart

```bash
pip install -r requirements.txt

# pick ONE provider — checked in this order: GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY
export GROQ_API_KEY=gsk_...           # Groq — free tier, very fast, OpenAI-compatible API
# or
export OPENAI_API_KEY=sk-...          # matches the required interface's example exactly
# or
export ANTHROPIC_API_KEY=sk-ant-...

python answer.py "Which colleges offer an MBA, and what do they cost?"
```

I run this with Groq day-to-day (`llama-3.3-70b-versatile` by default, or
`llama-3.1-8b-instant` for a cheaper/faster option — set with `MME_MODEL`). Groq's API
is OpenAI-compatible, so `_call_groq` in `rag.py` just points the `openai` SDK at
`https://api.groq.com/openai/v1` rather than pulling in a separate dependency — same
request/response shape, same token-usage reporting, so the cost-measurement code below
needed no special-casing.

Prints a single JSON object:
```json
{"answer": "...", "citations": ["C002", "C004"], "answered": true, "reason_if_unanswered": null}
```

Regenerate the seven published answers: `python run_all.py` → writes `answers.md`.
Run my own eval set: `python evals/run_evals.py`.
Measure real cost/latency numbers: `python evals/measure_cost.py` (requires a live API key — see Part D).

Model used defaults to `gpt-4o-mini` (OpenAI) or `claude-haiku-4-5-20251001` (Anthropic);
override with `MME_MODEL=...`.

## Design choices

**Retrieval: TF-IDF over dense embeddings, deliberately.** The corpus is 15 records,
~110 words each — about 2,000 tokens total, smaller than a single embedding model's
context window. I evaluated three options: (a) full-context stuffing every query, (b)
dense embeddings + a vector store, (c) TF-IDF (sparse lexical retrieval). I went with
TF-IDF as the default, for a concrete reason: dense embeddings add an API call, a
vector-store dependency, and nonzero latency and cost — for zero measurable recall
benefit at this corpus size, since college names, course names ("MBA", "B.Tech") and
key terms are almost always present verbatim in both the query and the record. TF-IDF
is exact, free, deterministic, and testable offline. For "broad" queries (list/compare/
"which colleges") I skip retrieval scoring altogether and pass the full 15-record
corpus — at this size that's cheaper and safer than risking a false-negative miss from
a top-k cutoff. **This is the one part of the brief I'd revisit first if the catalogue
grew past a few hundred colleges** — TF-IDF degrades on paraphrase and synonym
queries ("cheap" vs "affordable"), which dense embeddings handle natively. The code is
structured so swapping in an embedding-based `Retriever` is a single-class change
(`rag.Retriever`) — I didn't build it because I couldn't justify the cost for a
15-row corpus, which is itself the retrieval judgment call the brief asks for.

**Existential "does any college..." questions get full-corpus retrieval.** I found this
the hard way in testing: a question like "does any college offer Aerospace Engineering?"
is a claim about the *entire* 15-college dataset, but my original top-k retrieval only
handed the model 8 of 15 records — it then confidently said "no college offers this,"
a whole-dataset claim made on partial visibility. That's a real grounding gap, not a
model quirk: you can't truthfully rule something out across data you haven't fully
read. Fix: `retrieve()`'s broad-query detection now also matches "does any college",
"any college offer/in", and "is there a college", which routes these to the full
15-record corpus like list/compare queries. See Evaluation & Testing for what this
does and doesn't fully resolve.

**Numbers are never left to the model to recall.** Fees, cutoffs, hostel status, type,
and seats are read straight from the CSV into the context block for every retrieved
college (`college_to_record_text`) — the LLM's job is to read and phrase, not to
remember. I don't parse the question into a query plan and hit a database; I inject
full retrieved records and instruct the model, in the system prompt, to cite the
`college_id` for every claim and never use outside knowledge. This is a weaker
guarantee than "SQL for facts, LLM for prose," but it's simpler to ship and test in
the time available, and the guardrail below catches the most damaging failure mode.

**Numeric grounding needed a worked example, not just a rule.** Early testing showed
the model would correctly conclude "not eligible" but silently drop the actual cutoff
number from the answer — technically ungrounded even though the *reasoning* was
correct, since a student reading the answer can't verify it. An abstract instruction
("always state the number") wasn't reliably followed; adding one explicit good/bad
example pair to the system prompt fixed it consistently in testing. This is a small
but real lesson about prompting a 70B open-weights model at temperature 0: worked
examples beat abstract rules for format-compliance-style requirements.

**Citation guardrail.** After the LLM responds, I drop any `college_id` it cited that
wasn't actually in the retrieved set (`rag.answer_question`). This can't stop a wrong
number attributed to the *right* college, but it stops the model inventing a citation
to a college it was never shown — cheap insurance, verified in testing.

**Unit handling (fees).** The data dictionary calls this "the worst failure available
in this exercise," so it's handled explicitly rather than left to model judgment:
`detect_fee_unit_hint()` regex-matches "per semester," "lakh," and "total course cost"
in the question and injects an explicit conversion instruction into the prompt
(`fee_unit_note()`). Per-semester assumption: this dataset's `about` fields mention
some colleges bill "in two semester instalments" — I generalized that to "divide the
annual figure by 2" for **all** colleges when a per-semester question is asked, and I
say so explicitly in the answer every time, rather than silently returning the annual
figure. For "total course cost," the dataset has no per-college course-duration field,
so the system explicitly refuses to fabricate a multi-year total and says why.

**Diplomas.** `C005` (Shivalik Government Polytechnic) awards diplomas only. My rule:
never silently include or exclude it from "engineering colleges" — the system prompt
requires the model to flag it separately with a one-line reason when it's a marginal
fit, so the student sees the judgment call rather than inheriting mine invisibly.

**Costs beyond tuition.** Several `about` fields mention hostel/mess/studio/lab/kit
charges billed over and above `annual_fees_inr`. The system prompt requires the model
to surface these when a relevant college's `about` text mentions them, rather than
answering a budget question on tuition alone. This is enforced by instruction, not by
a hard filter, so it's the weakest guarantee in the system — see Evaluation & Testing.

**Similar names.** `C002` (Ganga Valley University, Haridwar) and `C014` (Ganga
Institute of Commerce, Dehradun) share a leading word. `Retriever.name_matches()`
requires ≥2 overlapping full-name tokens before treating a query as naming a specific
college, and the system prompt explicitly calls out that these two are unrelated —
tested in `eval_06`.

**`avg_placement_lpa = 0`.** Only `C006` (a medical college) has this. The system
prompt states explicitly that `0` means "not reported / not applicable," gives the
reason (MBBS/BDS graduates go to internship and PG entrance exams, not campus
recruitment), and forbids describing it as the worst-performing college. This rule
held in most runs but **regressed once during testing** — see Evaluation & Testing;
it's the guardrail I'd harden next with the same worked-example technique used for
numeric grounding above.

**Output contract.** A single JSON object matching the required schema, parsed
defensively (`parse_llm_json` strips code fences, falls back to regex-extracting the
outermost `{...}` if the model wraps the JSON in prose). I ask the model for
`response_format={"type": "json_object"}` on OpenAI, which removes most of this need,
but I kept the fallback since Anthropic's API has no equivalent strict mode.

## Evaluation & testing

`evals/eval_set.json` has 10 cases covering: exact fee lookup, cutoff-as-hard-floor,
the placement-zero special case, diploma-vs-degree, an intentionally unanswerable
question, similar-name disambiguation, per-semester conversion, a free-text-only
scholarship question, extra-charges-vs-budget, and a compound filter (government +
no hostel). `evals/run_evals.py` checks, per case: the `answered` flag, whether at
least one expected `college_id` appears in `citations`, and required/forbidden
substrings in the answer text.

**Current score: 8/10 (80%)**, measured against Groq's `llama-3.3-70b-versatile` at
temperature 0. Two failures, both instructive rather than fixed by brute force:

- **`eval_05` (aerospace engineering — expected `answered: false`, got `true`).**
  After the full-corpus retrieval fix above, the system now correctly checks all 15
  colleges before answering, and returns: *"No college in this dataset offers a
  Bachelor's degree in Aerospace Engineering,"* with `citations: []`. I think this
  answer is actually **correct**, and my own eval assertion is what's wrong. The
  `courses_offered` field is a complete per-college enumeration, so a "no" derived
  from checking all 15 of them isn't a guess — it's the same kind of grounded negative
  inference the brief's own PhD-in-Physics example calls for ("not in the data; it
  should not guess" — i.e. say no, don't refuse to answer). I'd update this eval's
  `expected_answered` to `true` with a forbidden-substring check that it never
  fabricates a "yes," rather than requiring an `I don't know`. I've left it failing
  as originally written rather than quietly loosening it, since the real fix here
  was in the retrieval layer (whole-dataset visibility before whole-dataset claims),
  and I'd rather flag the semantic disagreement than hide it.

- **`eval_03` (worst placement record) — regressed during testing.** This passed in
  an earlier run and failed in a later one with the exact same code and question: the
  model stated *"Nainital Institute of Medical Sciences has the worst placement
  record,"* which is precisely the forbidden phrasing rule 4 exists to prevent
  (`avg_placement_lpa = 0` means "not reported," not "worst"). Same prompt, same
  temperature=0 setting, different outcome across runs — a reminder that "temperature
  0" reduces but doesn't eliminate variance on hosted inference. This is the guardrail
  I'd harden next, the same way I fixed numeric grounding: add one explicit good/bad
  example pair for this exact case, and consider a deterministic post-check (regex for
  "worst" near a college_id whose `avg_placement_lpa` is 0, reject and regenerate if
  found) rather than relying on instruction-following alone for the domain's single
  most-named guardrail.

**What I'd add next if I had more time:** a numeric cross-check guardrail (extract
every number the model states next to a cited `college_id`, verify it against the
source row, reject and regenerate on mismatch) and a deterministic keyword check for
the placement-zero rule specifically, since it's the one rule that visibly regressed
under real (non-mocked) model variance during this build.

## Part C — Reflection

**Cost as usage grows.** Three levers, in the order I'd pull them: (1) cache — most
student questions cluster around a small set of intents (fees, cutoffs, hostel,
placements) for a small set of colleges; an exact-match or near-duplicate query cache
removes repeat LLM calls entirely. (2) Route by complexity — a cheap classifier (or
even the retrieval score itself: exact structured lookups vs. open-ended "which
college is best") sends simple factual lookups to a smaller/cheaper model or a
templated non-LLM response, and reserves the larger model for genuinely open-ended
reasoning. (3) Keep retrieval cheap — this prototype's TF-IDF choice already avoids
per-query embedding-API cost; at real scale (thousands of colleges) I'd move to a
local open-weights embedding model rather than a hosted embeddings API, so retrieval
cost stays flat as usage grows. One more lever the measured numbers surfaced during
this build: "broad" queries (list/compare/does-any-college) that pass the full corpus
are the expensive tail — a government-colleges-with-hostel-style filter query costs
roughly 4x a single-college lookup. A cheap pandas-level pre-filter for pure structured
filters (type, hostel, city) before ever calling the LLM would cut that tail sharply.

**Never stating a wrong fee or cutoff.** Structured fields are read from the source
table into the prompt verbatim, never re-typed or summarized by the model beforehand,
and the model is instructed to cite the record for every claim — but instruction alone
isn't a guarantee, and this build surfaced a concrete example of that (the `eval_03`
regression above, on a rule the domain explicitly warns is high-stakes). The guardrail
I'd add next: a post-generation regex pass that extracts every number the model states
next to a cited `college_id` and checks it against the source row; mismatches get the
response rejected and regenerated once, and logged for review if it fails twice. That
turns "the model is instructed not to hallucinate numbers" into "the system cannot
ship a wrong number without a human reviewing the log."

**What I'd build first if I joined tomorrow.** The numeric cross-check guardrail
described above, before any UI work — it's the gap between "technically correct" and
"practically wrong" that the data dictionary specifically warns about, and this build
gave a concrete example of instruction-following alone not being sufficient even at
temperature 0.

**Measuring whether AI is actually helping students.** Not accuracy-in-isolation —
downstream behavior: whether a session leads to a shortlist, an application, or a
counsellor conversation, compared to a non-AI-assisted control cohort. Alongside that,
a "did this answer match what we can verify" spot-check sample reviewed by a human
weekly, since silent factual drift wouldn't show up in engagement metrics until it had
already cost trust.

## Part D — Cost, With Numbers

Measured live against Groq's `llama-3.3-70b-versatile`, via `evals/measure_cost.py`,
using `time.perf_counter()` around the API call and the `usage` field the provider
already returns. Ten queries (the seven published questions plus three extra), run
after the prompt-grounding fixes described above — so these numbers reflect the
current, real system, not an earlier or hypothetical version.

| Metric | Measured value |
|---|---|
| Avg input tokens/query | **2,712** (system prompt + retrieved records; broad queries that pull the full 15-record corpus push this well above the ~600–900 tokens a single-college lookup costs) |
| Avg output tokens/query | **90** |
| Avg end-to-end latency/query | **1.01s** |
| Model used, cost/1M tokens | `llama-3.3-70b-versatile` — $0.59/1M input, $0.79/1M output (Groq's published rate; verify current rate at console.groq.com/pricing before relying on this) |
| Cost per 1,000 queries | **≈ ₹145** (`(2712 × 0.59 + 90 × 0.79) / 1,000,000 × 1000 × ₹87/USD`) |
| One-time embedding cost, full dataset | **₹0** — direct consequence of the TF-IDF retrieval choice (local, no embedding API call) |

Note on how these numbers moved during the build: input tokens and cost crept up
(~₹129 → ~₹145 per 1,000 queries) as I hardened the system prompt with the
full-corpus-retrieval fix and the numeric-grounding example — a real, measured
example of the tension between "add a guardrail" and "keep the prompt cheap." I kept
both fixes because grounding accuracy (25% of the brief's rubric) is worth more than
the ~₹16/1,000-query cost delta, but at real scale I'd offset it with the caching and
structured-pre-filter ideas in Part C rather than trimming the guardrails.

**At 50,000 queries/month, what breaks first?** Not cost — even at ₹145/1,000 queries,
50,000 queries/month is roughly ₹7,250/month, immaterial for a company running an
admissions platform. **Latency is the more likely first complaint** if the counsellor
experience is expected to feel like chat rather than a search box: ~1s per query is
fine for one-shot Q&A but noticeable in back-and-forth conversation, and broad queries
that stuff the full corpus are visibly slower (up to ~2s in testing) than single-college
lookups. **Accuracy is the one that actually matters most** and won't show up as a
metric until a student acts on a wrong number — the `eval_03` regression during this
build is a concrete, small-scale example of exactly that risk, which is why it's the
guardrail I'd instrument first even though it isn't the one that "breaks" operationally.

## What I'd do differently with more time

- Numeric cross-check guardrail (described above) — highest priority, and the
  `eval_03` regression during this build is direct evidence it's needed, not just a
  theoretical risk.
- A deterministic keyword check for the placement-zero rule specifically, since
  instruction-following alone visibly regressed on it once during testing.
- A confidence signal on retrieval itself (e.g., flag low-max-TF-IDF-score queries as
  candidates for "I'm not fully sure I found the right college" rather than pretending
  full confidence).
- Swap TF-IDF for a hybrid (TF-IDF + dense embeddings, reciprocal rank fusion) once the
  catalogue is large enough that lexical-only retrieval starts missing paraphrased
  queries — the corpus size, not the technique, was the deciding factor here.
- A larger, harder eval set (30+ cases) generated by paraphrasing the 10 I wrote, to
  check the system isn't just pattern-matching my exact phrasing.
- Resolve the `eval_05` semantic question properly (grounded-negative vs. unanswerable)
  with a product decision, not just a prompt choice — worth a real conversation with
  whoever owns the counsellor experience.

## Part B — Proof I've Shipped

*[TODO — fill in before submitting. A few sentences each:]*
- *What it did and who used it (rough scale).*
- *Your specific role — what you personally built.*
- *What broke or surprised you in production, and how you handled it.*
- *What it cost to run, and anything you did to bring that down.*
- *A link, demo, or short write-up if you have one.*

## Repo layout

```
answer.py          # required CLI entrypoint
rag.py              # retrieval + LLM wrapper (importable)
run_all.py          # regenerates answers.md for the 7 published questions
answers.md          # generated output (run run_all.py to produce/refresh)
data/
  sample_colleges.csv
  DATA_DICTIONARY.md
evals/
  eval_set.json     # 10 question/expected-answer pairs
  run_evals.py      # pass-rate checker
  measure_cost.py   # Part D live measurement helper
requirements.txt
README.md
```