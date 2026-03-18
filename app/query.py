from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.intent import process_query
from app.search import hybrid_search

router = APIRouter()

# Similarity threshold — if best chunk score is below this,
# we don't have enough evidence to answer.
# 0.35 is a reasonable starting point for mistral-embed cosine scores.
SIMILARITY_THRESHOLD = 0.35

# Friendly responses for non-search intents
GREETING_RESPONSES = {
    "greeting": "Hello! I'm your document assistant. Upload some PDFs and ask me anything about them.",
    "refusal": "I'm sorry, I can't help with that. I don't process personal information (PII), provide legal advice, or give medical diagnoses. Please ask me questions about the uploaded documents."
}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    intent: str
    sources: list
    needs_search: bool
    insufficient_evidence: bool = False


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main query endpoint. Full pipeline:
      1. Detect intent + transform query
      2. Handle greetings + refusals immediately (no search)
      3. Run hybrid search on knowledge base
      4. Check similarity threshold — return 'insufficient evidence' if too low
      5. Generate answer (added in Hour 8 — returns chunks for now)
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1 — intent detection + query transformation
    processed = process_query(request.question)
    intent = processed["intent"]
    needs_search = processed["needs_search"]
    search_query = processed["search_query"]

    # Step 2 — handle non-search intents immediately
    if not needs_search:
        response_text = GREETING_RESPONSES.get(
            intent,
            "I'm not sure how to help with that. Try asking a question about your uploaded documents."
        )
        return QueryResponse(
            answer=response_text,
            intent=intent,
            sources=[],
            needs_search=False
        )

    # Step 3 — hybrid search
    search_results = hybrid_search(search_query, top_k=request.top_k)
    chunks = search_results["chunks"]
    best_score = search_results["best_score"]

    # Step 4 — similarity threshold check (bonus feature)
    if best_score < SIMILARITY_THRESHOLD or not chunks:
        return QueryResponse(
            answer="Insufficient evidence. The uploaded documents don't contain enough relevant information to answer this question.",
            intent=intent,
            sources=[],
            needs_search=True,
            insufficient_evidence=True
        )

    # Step 5 — build sources list for citations
    sources = [
        {
            "source": chunk["source"],
            "page_num": chunk["page_num"],
            "excerpt": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"]
        }
        for chunk in chunks
    ]

    # Generation will be added in Hour 8
    # For now return the top chunk as a placeholder answer
    answer = f"[Generation coming in Hour 8]\n\nTop retrieved chunk:\n{chunks[0]['text']}"

    return QueryResponse(
        answer=answer,
        intent=intent,
        sources=sources,
        needs_search=True
    )
