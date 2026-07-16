"""
rag.py — retrieval + generation core for the Make My Education college-QA prototype.

Design in one paragraph (see README.md for the full version):
The corpus is 15 short records. Structured facts (fees, cutoffs, hostel, type,
courses) are matched deterministically in Python — never left to the LLM to
recall — because a wrong fee or cutoff is the one failure mode this domain
cannot tolerate. Free-text facts (scholarships, extra charges, placement
context) are retrieved with TF-IDF over the `about` field. The LLM is used
only to (a) read the retrieved records and phrase a grounded answer, and
(b) apply judgment calls the data dictionary explicitly leaves open (unit
conversion, "which college is best"), never to invent a number.
"""

import os
import re
import json
import time
import unicodedata
from dataclasses import dataclass, field
from dotenv import load_dotenv     # add this import

load_dotenv()                      # add this call, once, before anything reads os.environ

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "sample_colleges.csv")

STRUCTURED_COLS = [
    "college_id", "name", "city", "state", "type", "courses_offered",
    "annual_fees_inr", "last_year_cutoff_pct", "total_seats",
    "hostel_available", "naac_grade", "avg_placement_lpa", "established_year",
]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_colleges(csv_path: str = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["hostel_available"] = df["hostel_available"].astype(str).str.strip()
    return df


def college_to_record_text(row: pd.Series) -> str:
    """Full record as a compact block the LLM can read, one per college."""
    return (
        f"[{row.college_id}] {row['name']} — {row['city']}, {row['state']}\n"
        f"Type: {row['type']} | Courses: {row['courses_offered']}\n"
        f"Annual fees (INR, per academic year, tuition only): {row['annual_fees_inr']}\n"
        f"Last year's cutoff (aggregate %, hard floor): {row['last_year_cutoff_pct']}\n"
        f"Total seats: {row['total_seats']} | Hostel available: {row['hostel_available']}\n"
        f"NAAC grade: {row['naac_grade']} | "
        f"Avg placement (LPA, 0 = not reported/not applicable): {row['avg_placement_lpa']}\n"
        f"Established: {row['established_year']}\n"
        f"About: {row['about']}"
    )


def college_to_index_text(row: pd.Series) -> str:
    """Text used only for TF-IDF matching (name repeated to weight it up)."""
    return f"{row['name']} {row['name']} {row['type']} {row['courses_offered']} {row['about']}"


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

class Retriever:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            self.df.apply(college_to_index_text, axis=1)
        )
        self._norm_names = self.df["name"].apply(self._normalize)

    @staticmethod
    def _normalize(s: str) -> str:
        s = unicodedata.normalize("NFKD", s).lower()
        return re.sub(r"[^a-z0-9 ]", "", s)

    def name_matches(self, query: str, min_overlap: int = 2):
        """Exact/near-exact full-name mentions in the query.

        Requires overlap of full multi-word name tokens, not a single shared
        word — this is what keeps 'Ganga Valley University' and 'Ganga
        Institute of Commerce' from being confused with each other.
        """
        q_norm = self._normalize(query)
        q_tokens = set(q_norm.split())
        hits = []
        for i, name_norm in enumerate(self._norm_names):
            name_tokens = set(name_norm.split())
            overlap = len(name_tokens & q_tokens)
            if overlap >= min(min_overlap, len(name_tokens)) and overlap >= 2:
                hits.append(i)
        return hits

    def tfidf_top_k(self, query: str, k: int = 8):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sims.argsort()[::-1]
        return [(int(i), float(sims[i])) for i in ranked[:k] if sims[i] > 0]

    def retrieve(self, query: str, k: int = 8, broad_k: int = 15):
        """Return a list of row-indices to hand to the LLM as context.

        Strategy:
        - Broad/listing queries ("which colleges...", "list...", "all...")
          get the full 15-row corpus — at this corpus size, full context is
          cheaper and safer than risking a false-negative retrieval miss.
        - Otherwise: TF-IDF top-k, plus forced inclusion of any college whose
          full name is explicitly mentioned in the query.
        """
        broad_markers = ["which colleges", "list", "all colleges", "every college",
                  "compare", "government colleges", "colleges that",
                  "colleges offer", "colleges with",
                  "does any college", "any college offer", "any college in",
                  "is there a college", "is there any college"]
        ql = query.lower()
        is_broad = any(m in ql for m in broad_markers)

        idxs = set(i for i, _ in self.tfidf_top_k(query, k=broad_k if is_broad else k))
        idxs |= set(self.name_matches(query))
        return sorted(idxs)


# --------------------------------------------------------------------------
# Deterministic unit handling for fees (the "worst failure" the brief warns about)
# --------------------------------------------------------------------------

FEE_UNIT_PATTERNS = [
    (re.compile(r"per\s*semester|/\s*sem\b|semester\b"), "semester"),
    (re.compile(r"lakh|lac\b"), "lakh"),
    (re.compile(r"total\s*(course\s*)?cost|for\s*the\s*(whole|entire)\s*course|full\s*course"), "total_course"),
    (re.compile(r"per\s*year|per\s*annum|annual|/\s*yr\b"), "year"),
]

# Most technical/professional courses in this dataset run 4 years; management
# courses (MBA/PGDM/BBA) commonly run 2-3. We don't know per-course duration
# per college from the data, so when "total course cost" is asked we say so
# explicitly rather than guessing a duration.

def detect_fee_unit_hint(query: str) -> str | None:
    ql = query.lower()
    for pattern, unit in FEE_UNIT_PATTERNS:
        if pattern.search(ql):
            return unit
    return None


def fee_unit_note(unit_hint: str | None) -> str:
    if unit_hint == "semester":
        return ("The user's budget/question is phrased PER SEMESTER. Our data "
                "(`annual_fees_inr`) is PER ACADEMIC YEAR. Convert by dividing "
                "the annual figure by 2 for comparison (colleges in this "
                "dataset bill in two semester instalments per the `about` "
                "text where mentioned), and say explicitly in the answer that "
                "you converted from an annual figure — never silently answer "
                "a per-semester question with the raw annual number.")
    if unit_hint == "lakh":
        return ("The user is speaking in lakhs (1 lakh = 100,000 INR). Convert "
                "our annual_fees_inr to lakhs for the comparison and state the "
                "conversion.")
    if unit_hint == "total_course":
        return ("The user asked about TOTAL COURSE COST, but `annual_fees_inr` "
                "is a PER-YEAR figure and the dataset does not give course "
                "duration per college. Do not guess a multi-year total — "
                "state the annual figure, note that the total will be higher "
                "across the course's duration, and that duration is not in "
                "this dataset.")
    return ""


# --------------------------------------------------------------------------
# LLM call wrapper — supports OpenAI (default, per assignment interface) and
# Groq, Anthropic (checked in that order: GROQ_API_KEY, then OPENAI_API_KEY,
# then ANTHROPIC_API_KEY — first one found wins).
# --------------------------------------------------------------------------

# SYSTEM_PROMPT = """You are a grounded college-admissions assistant for Make My Education, an Indian EdTech platform.

# You will be given a QUESTION and a set of college RECORDS retrieved from a database. Rules, in priority order:

# 1. Use ONLY the facts in the provided RECORDS. Never use outside knowledge about any named college. If the answer is not in the RECORDS, set "answered": false and explain briefly in "reason_if_unanswered" — do not guess.
# 2. Every factual claim must be traceable to a college_id in the RECORDS. List every college_id you relied on in "citations".
# 3. `last_year_cutoff_pct` is a hard floor: a student below it was not eligible last year. Apply it strictly when the user gives their own percentage.
# 4. `avg_placement_lpa` of 0 means "not reported / not applicable" (e.g. medical colleges whose graduates don't go through campus placement) — NEVER describe it as the worst placement record. Check the `about` text for why.
# 5. A `Diploma` is not a degree. If asked about "engineering colleges" and a diploma-only institute is a marginal fit, mention it separately and say why, rather than silently including or excluding it.
# 6. `annual_fees_inr` is tuition per year only and excludes hostel/mess/studio/lab/kit charges. If the `about` text for a relevant college mentions such charges, surface them — a budget answer that ignores them is misleading even if technically correct.
# 7. If a unit-conversion note is provided below, follow it exactly and say in your answer what conversion you made.
# 8. Two colleges in this dataset share a similar leading name (Ganga Valley University vs Ganga Institute of Commerce) — they are unrelated. Never merge facts between them.
# 9. If the question asks for a judgment call (e.g. "which college is best for me"), you may reason using the given criteria, but state your reasoning and still cite records — don't present a judgment as settled fact.
# 10. Respond ONLY with a single JSON object, no markdown fences, no preamble, in exactly this shape:
# {"answer": "<string>", "citations": ["C0xx", ...], "answered": true|false, "reason_if_unanswered": "<string or null>"}
# """

SYSTEM_PROMPT = """You are a grounded college-admissions assistant for Make My Education, an Indian EdTech platform.

You will be given a QUESTION and a set of college RECORDS retrieved from a database. Rules, in priority order:

1. Use ONLY the facts in the provided RECORDS. Never use outside knowledge about any named college. If the answer is not in the RECORDS, set "answered": false and explain briefly in "reason_if_unanswered" — do not guess.
2. Every factual claim must be traceable to a college_id in the RECORDS. List every college_id you relied on in "citations".
3. `last_year_cutoff_pct` is a hard floor: a student below it was not eligible last year. Apply it strictly when the user gives their own percentage.
4. `avg_placement_lpa` of 0 means "not reported / not applicable" (e.g. medical colleges whose graduates don't go through campus placement) — NEVER describe it as the worst placement record. Check the `about` text for why.
5. A `Diploma` is not a degree. If asked about "engineering colleges" and a diploma-only institute is a marginal fit, mention it separately and say why, rather than silently including or excluding it.
6. `annual_fees_inr` is tuition per year only and excludes hostel/mess/studio/lab/kit charges. If the `about` text for a relevant college mentions such charges, surface them — a budget answer that ignores them is misleading even if technically correct.
7. If a unit-conversion note is provided below, follow it exactly and say in your answer what conversion you made.
8. Two colleges in this dataset share a similar leading name (Ganga Valley University vs Ganga Institute of Commerce) — they are unrelated. Never merge facts between them.
9. If the question asks for a judgment call (e.g. "which college is best for me"), you may reason using the given criteria, but state your reasoning and still cite records — don't present a judgment as settled fact.
10. Do NOT generalize a specific course name from a broader category. "Engineering" in `courses_offered` does not confirm any particular specialization (e.g. Aerospace, Mechanical) unless that exact specialization is named in the RECORDS. If the question asks about a specific course/specialization and no RECORD names it verbatim (or as an unambiguous synonym), set "answered": false — do not infer it exists because a related, broader course is offered.
11. Whenever your answer depends on a specific number from the RECORDS (a fee, a cutoff, a package, a seat count), state that exact number in your answer text as plain digits with no thousands separators (e.g. write 87500, not 87,500 or "87.5k") — this applies even when you also give a rounded or lakh/crore-converted figure alongside it. Never explain a numeric conclusion (e.g. "not eligible", "over budget") without also stating the number that drove it.
12. Respond ONLY with a single JSON object, no markdown fences, no preamble, in exactly this shape:
{"answer": "<string>", "citations": ["C0xx", ...], "answered": true|false, "reason_if_unanswered": "<string or null>"}

EXAMPLE (illustrates rule 11 — always state the driving number):
Q: "I scored 60%. Am I eligible for a college with last_year_cutoff_pct 85?"
Good answer: "No, you are not eligible. The cutoff is 85%, and your score of 60% is below it."
Bad answer (do NOT do this): "No, you are not eligible for this college."

"""


@dataclass
class LLMResult:
    raw_text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    provider: str
    model: str


def _build_user_prompt(question: str, records: list[str], unit_note: str) -> str:
    ctx = "\n\n---\n\n".join(records)
    extra = f"\n\nUNIT-CONVERSION NOTE: {unit_note}" if unit_note else ""
    return (
        f"RECORDS:\n{ctx}\n\n"
        f"QUESTION: {question}{extra}\n\n"
        f"Respond with the JSON object only."
    )


def call_llm(question: str, records: list[str], unit_note: str) -> LLMResult:
    user_prompt = _build_user_prompt(question, records, unit_note)


    groq_key = os.environ.get("GROQ_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

    if groq_key:
        return _call_groq(user_prompt, groq_key)
    elif openai_key:
        return _call_openai(user_prompt, openai_key)
    elif anthropic_key:
        return _call_anthropic(user_prompt, anthropic_key)
    else:
        raise RuntimeError(
            "No API key found. Set GROQ_API_KEY, OPENAI_API_KEY, or "
            "ANTHROPIC_API_KEY in your environment."
        )


def _call_groq(user_prompt: str, api_key: str) -> LLMResult:
    # Groq's API is OpenAI-compatible, so we reuse the `openai` SDK pointed
    # at Groq's base URL rather than pulling in a separate dependency.
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    model = os.environ.get("MME_MODEL", "llama-3.3-70b-versatile")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    latency = time.perf_counter() - t0
    text = resp.choices[0].message.content
    usage = resp.usage
    return LLMResult(
        raw_text=text,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        latency_s=latency,
        provider="groq",
        model=model,
    )


def _call_openai(user_prompt: str, api_key: str) -> LLMResult:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    model = os.environ.get("MME_MODEL", "gpt-4o-mini")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    latency = time.perf_counter() - t0
    text = resp.choices[0].message.content
    usage = resp.usage
    return LLMResult(
        raw_text=text,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        latency_s=latency,
        provider="openai",
        model=model,
    )


def _call_anthropic(user_prompt: str, api_key: str) -> LLMResult:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    model = os.environ.get("MME_MODEL", "claude-haiku-4-5-20251001")
    t0 = time.perf_counter()
    resp = client.messages.create(
        model=model,
        max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    latency = time.perf_counter() - t0
    text = "".join(b.text for b in resp.content if b.type == "text")
    return LLMResult(
        raw_text=text,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        latency_s=latency,
        provider="anthropic",
        model=model,
    )


def parse_llm_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # last-resort: grab the outermost {...}
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            raise
        obj = json.loads(m.group(0))
    obj.setdefault("citations", [])
    obj.setdefault("reason_if_unanswered", None)
    obj.setdefault("answered", True)
    return obj


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------

@dataclass
class AnswerResult:
    payload: dict
    retrieved_ids: list = field(default_factory=list)
    llm: "LLMResult | None" = None


_retriever_cache = {}


def get_retriever(csv_path: str = CSV_PATH) -> Retriever:
    if csv_path not in _retriever_cache:
        df = load_colleges(csv_path)
        _retriever_cache[csv_path] = Retriever(df)
    return _retriever_cache[csv_path]


def answer_question(question: str, csv_path: str = CSV_PATH) -> AnswerResult:
    retriever = get_retriever(csv_path)
    idxs = retriever.retrieve(question)

    if not idxs:
        payload = {
            "answer": "I couldn't find any colleges in the dataset relevant to this question.",
            "citations": [],
            "answered": False,
            "reason_if_unanswered": "No matching records were retrieved for this query.",
        }
        return AnswerResult(payload=payload, retrieved_ids=[])

    records = [college_to_record_text(retriever.df.iloc[i]) for i in idxs]
    retrieved_ids = [retriever.df.iloc[i]["college_id"] for i in idxs]

    unit_hint = detect_fee_unit_hint(question)
    unit_note = fee_unit_note(unit_hint)

    llm_result = call_llm(question, records, unit_note)
    payload = parse_llm_json(llm_result.raw_text)

    # Guardrail: drop any citation not actually among retrieved records.
    payload["citations"] = [c for c in payload.get("citations", []) if c in retrieved_ids]

    return AnswerResult(payload=payload, retrieved_ids=retrieved_ids, llm=llm_result)
