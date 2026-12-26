"""Detail Agent: free-text Hindi/English reply -> structured JSON.

Two interchangeable implementations behind ``DetailExtractor.extract``:

1. **LLM path (preferred when a key is set)** — LangChain chat model
   (Groq if ``GROQ_API_KEY``, else Gemini if ``GEMINI_API_KEY`` /
   ``GOOGLE_API_KEY``) with ``with_structured_output(ExtractedDetails)``
   and a conversation prompt. Any failure falls through to path 2.
2. **Rule-based fallback** — deterministic keyword/regex parser. This is
   what makes the whole demo (and all 8 test cases) pass with zero keys,
   and it doubles as the documented backup if the LLM times out in
   production (see docs/integration_design.md).

Both return the same dict shape (``ExtractedDetails``), so the graph
never knows which path produced the extraction.
"""

from __future__ import annotations

import os
import re

from src.state import TIME_SLOTS, ExtractedDetails

# --- keyword tables ---------------------------------------------------------
APPLIANCES = [
    (("washing machine", "kapde dhone"), "washing machine"),
    (("fridge", "refrigerator", "freeze"), "fridge"),
    (("air conditioner", " a.c", " ac ", "ac se", "ac ka"), "AC"),
    (("geyser",), "geyser"),
    (("microwave",), "microwave"),
]
SYMPTOMS = [
    (("burning smell", "jalne ki", "jaln", "smell"), "burning smell"),
    (("paani leak", "water leak", "leaking", "tapak", "leakage", "leak ho", "leak hai"), "leakage"),
    (("not cooling", "cooling nahi", "cooling issue", "thanda nahi"), "not cooling"),
    (("not heating", "garam nahi", "heating issue", "not heat"), "not heating"),
    (("awaaz", "noise", "sound aa", "ajeeb awaaz"), "noise"),
    (("display",), "display issue"),
    (("band ho", "stopped working", "band hai"), "stopped working"),
    (("temperature",), "temperature issue"),
    (("draining", "drain nahi"), "not draining"),
    (("filter",), "filter cleaning"),
]
HINDI_WORDS = {
    "mera", "meri", "mere", "hai", "hoon", "paas", "kal", "subah", "shaam",
    "awaaz", "badboo", "boo", "kharcha", "kitna", "aap", "raha", "rahi",
    "chahiye", "kar", "do", "nahi", "bhi", "ke", "ka", "ki", "ho", "aa",
    "sakta", "sakte", "chalega", "kabhi", "kya", "lagega",
}
OPT_OUT_PHRASES = [
    "do not call me again", "don't call me again", "dont call me again",
    "do not call again", "mat call", "dobara call mat", "call mat karo",
    "never call", "stop calling", "opt out", "opt-out",
]
URGENT_PHRASES = [
    "burning smell", "jalne ki boo", "jalne ki badboo", "smoke", "dhuaan",
    "fire", "aag lag", "sparking", "chingaari",
]
CANCEL_PHRASES = [
    "will not be home", "won't be home", "wont be home", "not be home",
    "ghar par nahi", "nahi hoga", "cannot be home", "can't be home",
    "please cancel", "cancel my", "cancel the visit", "rukwa do",
]
VAGUE_PHRASES = [
    "sometime", "some time", "maybe", "whenever", "anytime", "any time",
    "after lunch", "kabhi bhi", "shaayad", "shayad", "morning sometime",
    "evening sometime", "any of the",
]
ACCEPT_WORDS = [
    "yes", "haan", "han", "ok", "okay", "chalega", "theek hai", "thik hai",
    "works for me", "fine", "sure", "that works", "alternative works",
    "woh chalega", "wo chalega",
]
REJECT_WORDS = ["no ", "na", "nahi", "not work", "doesn't work", "dont", "don't"]

_HINDI_NUMBERS = {
    "nau": 9, "gyarah": 11, "do baje": 2, "chaar baje": 4, "ek baje": 1,
}


def _detect_language(text: str) -> str:
    if any("\u0900" <= ch <= "\u097F" for ch in text):  # Devanagari
        return "hi"
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    return "hi" if len(tokens & HINDI_WORDS) >= 2 else "en"


def parse_slot(text: str) -> str | None:
    """Map phrases like '9 se 11', '11 to 1', '14:00-16:00' to a TIME_SLOTS entry."""
    lowered = text.lower()
    for word, num in _HINDI_NUMBERS.items():
        lowered = re.sub(rf"\b{re.escape(word)}\b", str(num), lowered)
    # Normalise 2-digit hours with minutes: 14:00 -> 14
    lowered = re.sub(r"(\d{1,2}):\d{2}", r"\1", lowered)
    for m in re.finditer(r"(\d{1,2})\s*(?:-|to|se|and)\s*(\d{1,2})", lowered):
        start, end = int(m.group(1)), int(m.group(2))
        if end == 1 and start == 11:
            end = 13
        elif end in (2, 3, 4, 5, 6) and start <= 6:
            start, end = start + 12, end + 12
        candidate = f"{start:02d}:00-{end:02d}:00"
        if candidate in TIME_SLOTS:
            return candidate
    return None


def parse_landmark(text: str) -> str | None:
    filler = {"main", "mera", "meri", "mere", "i", "mera", "hoon", "rehta", "rehti"}
    patterns = [
        r"(?:near|beside|opposite|around)\s+([A-Za-z][A-Za-z0-9\s&'-]{1,30}?)(?:,|\.| and | kal | tomorrow|\s+\d|$)",
        r"([A-Za-z][A-Za-z0-9\s&'-]{1,30}?)\s+ke paas",
        r"landmark(?:\s+hai)?[:\s]+([A-Za-z][A-Za-z0-9\s&'-]{1,30}?)(?:,|\.|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            words = [w for w in m.group(1).strip().split() if w.lower() not in filler]
            # Keep at most the last 3 words: "Main MG Road" -> "MG Road".
            landmark = " ".join(words[-3:]).strip(" ,.")
            landmark = re.sub(r"\s+(kal|tomorrow|please|hai)$", "", landmark, flags=re.I).strip()
            if landmark:
                return landmark.title() if landmark.islower() else landmark
    return None


def parse_problem(text: str) -> str | None:
    lowered = " " + text.lower() + " "
    appliance = None
    for phrases, name in APPLIANCES:
        if any(p in lowered for p in phrases):
            appliance = name
            break
    symptom = None
    for phrases, name in SYMPTOMS:
        if any(p in lowered for p in phrases):
            symptom = name
            break
    if appliance and symptom:
        return f"{appliance} {symptom}"
    return appliance or symptom


def is_acceptance(text: str) -> bool:
    lowered = text.lower()
    if any(p in lowered for p in ["not work", "doesn't work", "nahi chalega", "no, that"]):
        return False
    return any(re.search(rf"\b{re.escape(w)}\b", lowered) for w in ACCEPT_WORDS)


def extract_rules(text: str, *, is_reschedule_call: bool = False) -> dict:
    """Deterministic Hindi/English -> JSON extraction (the offline path)."""
    lowered = text.lower()
    slot = parse_slot(text)
    timing_vague = slot is None and any(p in lowered for p in VAGUE_PHRASES)

    # Question routing (RAG) — checked early so a price question carrying a
    # symptom word is still treated as a question, not a booking change.
    question_type = None
    if any(p in lowered for p in ["how much", "kitna kharcha", "kitna lagega", "cost?", "price?", "charges?"]):
        if any(p in lowered for p in ["repair", "total", "exact"]):
            question_type = "repair_cost"
        else:
            question_type = "visit_fee"
    elif any(p in lowered for p in ["visit fee", "inspection fee", "visiting charge", "kya charge", "what is the fee"]):
        question_type = "visit_fee"
    elif any(p in lowered for p in ["warranty", "payment", "pay by", "when will", "arrival"]):
        question_type = "faq"

    if any(p in lowered for p in OPT_OUT_PHRASES):
        intent = "opt_out"
    elif any(p in lowered for p in URGENT_PHRASES):
        intent = "urgent"
    elif question_type:
        intent = "question"
    elif any(p in lowered for p in CANCEL_PHRASES):
        intent = "cancel"
    elif timing_vague:
        intent = "unclear"
    elif is_reschedule_call or any(p in lowered for p in ["reschedule", "move my", "change the time", "another slot", "new time", "dobara time", "naya time", "time decide"]):
        intent = "reschedule"
    else:
        intent = "confirm"

    problem = parse_problem(text)
    landmark = parse_landmark(text)
    needs_clarification = bool(
        timing_vague
        or (intent == "reschedule" and slot is None)
        or (intent == "unclear")
    )
    found = sum(1 for v in (problem, landmark, slot) if v)
    confidence = {3: 0.95, 2: 0.8, 1: 0.6, 0: 0.35}.get(found, 0.35)
    if intent in ("urgent", "opt_out", "cancel", "question"):
        confidence = max(confidence, 0.85)

    data = ExtractedDetails(
        problem=problem,
        landmark=landmark,
        preferred_time_slot=slot,
        language=_detect_language(text),
        intent=intent,
        confidence=confidence,
        needs_clarification=needs_clarification,
        timing_vague=timing_vague,
        question_type=question_type,
    )
    return data.model_dump()


class DetailExtractor:
    """LLM structured output when a key exists, rule-based otherwise."""

    def __init__(self):
        self.last_method = "rule_based"
        self._llm = None
        self._llm_tried = False

    def _get_llm(self):
        if self._llm_tried:
            return self._llm
        self._llm_tried = True
        try:
            if os.getenv("GROQ_API_KEY"):
                from langchain_groq import ChatGroq

                self._llm = ChatGroq(
                    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0,
                    timeout=30,
                )
                self.last_method = "langchain_groq_structured"
            elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._llm = ChatGoogleGenerativeAI(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    temperature=0,
                )
                self.last_method = "langchain_gemini_structured"
        except Exception:
            self._llm = None
            self.last_method = "rule_based"
        return self._llm

    def extract(self, text: str, *, is_reschedule_call: bool = False) -> dict:
        llm = self._get_llm()
        if llm is not None:
            try:
                from langchain_core.prompts import ChatPromptTemplate

                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "You extract repair-visit details from a customer reply. "
                            "Return ONLY the structured fields. Slots are exactly one of "
                            f"{TIME_SLOTS} or null if the time is vague/absent. "
                            "intent is one of confirm|reschedule|cancel|unclear|urgent|opt_out|question. "
                            "Use urgent for burning smell/smoke/fire, opt_out for 'do not call me again'.",
                        ),
                        ("human", "{text}\nContext: this reply follows a {call_type} key press."),
                    ]
                )
                chain = prompt | llm.with_structured_output(ExtractedDetails)
                result = chain.invoke(
                    {"text": text, "call_type": "reschedule" if is_reschedule_call else "confirm"}
                )
                data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                # Safety rail: overrides a model that misses an obvious opt-out/urgent.
                rules = extract_rules(text, is_reschedule_call=is_reschedule_call)
                if rules["intent"] in ("urgent", "opt_out"):
                    data["intent"] = rules["intent"]
                if rules["preferred_time_slot"]:
                    data["preferred_time_slot"] = rules["preferred_time_slot"]
                return data
            except Exception:
                self.last_method = "rule_based_after_llm_error"
        return extract_rules(text, is_reschedule_call=is_reschedule_call)
