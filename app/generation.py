import os
from mistralai import Mistral

client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))

# ─────────────────────────────────────────────
# Prompt Templates — one per intent type
# ─────────────────────────────────────────────
# Why different templates per intent?
# A "list" question deserves bullet points. A "comparison" deserves a table.
# A "factual" question deserves a clear paragraph.
# Using the same template for all intents produces generic, less useful answers.

SYSTEM_PROMPTS = {
    "factual": """You are a precise document assistant. Answer the user's question using ONLY the provided context.
- Write a clear, concise paragraph answer
- Cite the source document name when referencing specific facts
- If the context does not contain enough information, say so clearly
- Do NOT invent facts or use outside knowledge""",

    "list": """You are a precise document assistant. Answer the user's question using ONLY the provided context.
- Format your answer as a numbered or bulleted list
- Each item should be a clear, complete point
- Cite source document names where relevant
- Do NOT invent facts or use outside knowledge""",

    "comparison": """You are a precise document assistant. Answer the user's question using ONLY the provided context.
- Format your answer as a structured comparison
- Use a table if comparing multiple attributes, otherwise use clear sections
- Cite source document names where relevant
- Do NOT invent facts or use outside knowledge""",
}

# Default fallback template
DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPTS["factual"]


def build_context(chunks: list) -> str:
    """
    Format retrieved chunks into a readable context block for the LLM.
    Each chunk is labeled with its source and page number.

    Why label chunks?
    The LLM can reference specific sources in its answer,
    making citations accurate and verifiable.
    """
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Source {i+1}: {chunk['source']}, Page {chunk['page_num']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def generate_answer(question: str, chunks: list, intent: str = "factual") -> str:
    """
    Generate an answer using Mistral with the appropriate prompt template.

    Steps:
    1. Select system prompt based on intent
    2. Build context from retrieved chunks
    3. Call Mistral with system + context + question
    4. Return the generated answer text

    We use mistral-large for generation (quality matters here)
    and mistral-small for intent detection (speed/cost matters there).
    """
    system_prompt = SYSTEM_PROMPTS.get(intent, DEFAULT_SYSTEM_PROMPT)
    context = build_context(chunks)

    user_message = f"""Context from uploaded documents:

{context}

---

Question: {question}

Answer based only on the context above:"""

    response = client.chat.complete(
        model="mistral-large-latest",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()
