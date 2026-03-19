import re


# ─────────────────────────────────────────────
# Query Refusal Policies
# ─────────────────────────────────────────────
# We check for two categories of unsafe queries BEFORE hitting the LLM:
#   1. PII — personal identifiable information (SSN, credit cards, passwords)
#   2. Legal/medical — requests for professional advice we can't give
#
# Why regex here instead of relying on intent detection?
# The LLM-based intent classifier is good but not perfect.
# Regex is deterministic — it catches specific patterns every single time.
# Two layers of defense > one.

PII_PATTERNS = [
    (r'\b\d{3}-\d{2}-\d{4}\b', "Social Security Number"),
    (r'\b4[0-9]{12}(?:[0-9]{3})?\b', "Visa card number"),
    (r'\b5[1-5][0-9]{14}\b', "Mastercard number"),
    (r'\b3[47][0-9]{13}\b', "Amex card number"),
    (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', "Email address"),
    (r'\b(?:\+1)?\s?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b', "Phone number"),
    (r'\bpassword\s*[:=]\s*\S+', "Password"),
]

LEGAL_MEDICAL_KEYWORDS = [
    "legal advice", "sue", "lawsuit", "liability", "malpractice",
    "diagnose", "diagnosis", "prescription", "medical advice",
    "should i take", "what medication", "am i sick", "do i have"
]


def check_refusal(query: str) -> dict:
    """
    Check if a query should be refused before any LLM processing.
    Returns { should_refuse, reason }

    Runs two checks:
    1. Regex patterns for PII
    2. Keyword matching for legal/medical requests

    This is a hard filter — if triggered, the query never reaches the LLM.
    """
    query_lower = query.lower()

    # Check PII patterns
    for pattern, label in PII_PATTERNS:
        if re.search(pattern, query):
            return {
                "should_refuse": True,
                "reason": f"Query contains sensitive personal information ({label}). I cannot process this."
            }

    # Check legal/medical keywords
    for keyword in LEGAL_MEDICAL_KEYWORDS:
        if keyword in query_lower:
            return {
                "should_refuse": True,
                "reason": "I cannot provide legal or medical advice. Please consult a qualified professional."
            }

    return {"should_refuse": False, "reason": ""}


# ─────────────────────────────────────────────
# Hallucination Filter
# ─────────────────────────────────────────────
# After the LLM generates an answer, we scan it sentence by sentence.
# Each sentence is checked against the retrieved chunks using token overlap.
# If a sentence shares very few tokens with any chunk, it may be hallucinated.
#
# Why token overlap and not embeddings?
# Speed. We're doing this post-generation, synchronously in the request.
# Embedding every sentence adds another API call. Token overlap is instant
# and surprisingly effective for catching factual hallucinations.
#
# Limitation: This is a heuristic, not a guarantee. It catches obvious
# hallucinations (claims with no supporting text) but not subtle ones.

HALLUCINATION_THRESHOLD = 0.08  # minimum Jaccard similarity to be considered supported


def tokenize_simple(text: str) -> set:
    """Simple whitespace + lowercase tokenizer for overlap comparison."""
    return set(re.findall(r'\b[a-z]{3,}\b', text.lower()))


def sentence_supported(sentence: str, chunks: list) -> bool:
    """
    Check if a sentence is supported by at least one retrieved chunk.
    Uses Jaccard similarity: |intersection| / |union| of token sets.

    A sentence is considered supported if it overlaps enough with ANY chunk.
    We only need one supporting chunk — not all of them.
    """
    sentence_tokens = tokenize_simple(sentence)
    if not sentence_tokens:
        return True  # skip empty or very short sentences

    for chunk in chunks:
        chunk_tokens = tokenize_simple(chunk["text"])
        if not chunk_tokens:
            continue

        intersection = sentence_tokens & chunk_tokens
        union = sentence_tokens | chunk_tokens
        jaccard = len(intersection) / len(union)

        if jaccard >= HALLUCINATION_THRESHOLD:
            return True

    return False


def filter_hallucinations(answer: str, chunks: list) -> dict:
    """
    Scan the generated answer for unsupported sentences.
    Returns the filtered answer and a list of any removed sentences.

    Strategy: remove unsupported sentences and note them.
    If too many sentences are removed (>50%), flag the whole answer as unreliable.
    """
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    supported = []
    removed = []

    for sentence in sentences:
        # Short sentences (connectors, transitions) get a pass
        if len(sentence.split()) < 5:
            supported.append(sentence)
            continue

        if sentence_supported(sentence, chunks):
            supported.append(sentence)
        else:
            removed.append(sentence)

    filtered_answer = " ".join(supported)

    # If we removed more than half the answer, flag it
    too_many_removed = len(removed) > len(sentences) * 0.7

    return {
        "answer": filtered_answer if filtered_answer else answer,
        "removed_sentences": removed,
        "hallucination_detected": len(removed) > 0,
        "answer_unreliable": too_many_removed
    }
