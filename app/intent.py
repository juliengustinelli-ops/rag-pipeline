import os
import json
from mistralai import Mistral

client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))

# ─────────────────────────────────────────────
# Intent Detection
# ─────────────────────────────────────────────
# Before running an expensive search + LLM generation, we classify the query.
# This saves API calls and gives us the right response template.
#
# Intent types:
#   factual    — "What is the interest rate?" → paragraph answer
#   list       — "What are the key risks?" → bullet points
#   comparison — "Compare X and Y" → table format
#   greeting   — "Hello", "Thanks" → no search needed, friendly reply
#   refusal    — PII / legal / medical → policy refusal, no search

INTENT_PROMPT = """You are a query classifier for a document Q&A system.

Classify the user query into exactly one of these intents:
- factual: a question that needs a specific answer from the documents
- list: a question asking for multiple items, steps, or examples
- comparison: a question comparing two or more things
- greeting: a greeting, thanks, or conversational message (no document search needed)
- refusal: contains PII (SSN, credit card, passwords), legal advice requests, or medical diagnosis requests

Also decide: does this query require searching the knowledge base? (true/false)
Greetings and refusals do NOT require search.

Respond ONLY with valid JSON in this exact format:
{
  "intent": "<factual|list|comparison|greeting|refusal>",
  "needs_search": <true|false>,
  "reason": "<one sentence explaining your classification>"
}

Query: """


def detect_intent(query: str) -> dict:
    """
    Classify the user query using Mistral.
    Returns intent type, whether search is needed, and a reason.

    We use a strict JSON prompt so the response is always parseable.
    Temperature 0 makes classification deterministic.
    """
    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": INTENT_PROMPT + query}],
        temperature=0
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: assume factual + needs search if parsing fails
        result = {
            "intent": "factual",
            "needs_search": True,
            "reason": "Could not parse intent — defaulting to factual search."
        }

    return result


# ─────────────────────────────────────────────
# Query Transformation
# ─────────────────────────────────────────────
# Raw user queries are often short and conversational.
# "interest rate?" is a poor search query — too vague.
# We rewrite it into a richer version that retrieves better chunks.
#
# This is a lightweight version of HyDE (Hypothetical Document Embeddings):
# instead of generating a full fake answer, we expand the query into
# a more descriptive search-optimized phrase.

TRANSFORM_PROMPT = """You are a search query optimizer for a document retrieval system.

Rewrite the user query into a clear, specific search query that will retrieve the most relevant passages from a document knowledge base.

Rules:
- Make it more specific and descriptive
- Keep it as a question or declarative phrase
- Do NOT answer the question — only rewrite it for better search
- Keep it under 30 words
- Return ONLY the rewritten query, nothing else

Original query: """


def transform_query(query: str) -> str:
    """
    Rewrite the user query to improve retrieval quality.
    Returns the expanded query string.

    Why? Short queries like 'interest rates?' match poorly.
    A rewritten query like 'Federal Reserve interest rate policy decisions 2024'
    retrieves far more relevant chunks.
    """
    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": TRANSFORM_PROMPT + query}],
        temperature=0
    )

    transformed = response.choices[0].message.content.strip()

    # If something went wrong, fall back to original query
    if not transformed or len(transformed) > 200:
        return query

    return transformed


def process_query(query: str) -> dict:
    """
    Main entry point for query processing.
    1. Detect intent
    2. If search is needed, transform the query
    Returns a dict with intent info + the search query to use.
    """
    intent = detect_intent(query)

    search_query = query
    if intent.get("needs_search"):
        search_query = transform_query(query)

    return {
        "original_query": query,
        "search_query": search_query,
        "intent": intent.get("intent", "factual"),
        "needs_search": intent.get("needs_search", True),
        "reason": intent.get("reason", "")
    }
