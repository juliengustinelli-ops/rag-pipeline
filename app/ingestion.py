import os
import pdfplumber
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from app.store import chunk_text, embed_chunks, add_to_store, get_store_stats

router = APIRouter()

# In-memory store for raw extracted pages
# Structure: { filename: [ { page_num, text } ] }
extracted_pages: dict = {}


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> List[dict]:
    """
    Extract text from a PDF file given its raw bytes.
    Returns a list of { page_num, text } dicts — one per page.
    Skips pages with no extractable text (e.g. scanned images).
    """
    pages = []
    try:
        import io
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "page_num": i + 1,
                        "text": text.strip()
                    })
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse {filename}: {str(e)}")

    if not pages:
        raise HTTPException(
            status_code=400,
            detail=f"{filename} contains no extractable text. It may be a scanned image PDF."
        )

    return pages


@router.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Accepts one or more PDF files.
    Extracts text from each page and stores in memory.
    Returns a summary of what was ingested.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results = []

    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is not a PDF. Only PDF files are supported."
            )

        file_bytes = await file.read()
        pages = extract_text_from_pdf(file_bytes, file.filename)

        extracted_pages[file.filename] = pages

        # Chunk and embed each page
        all_chunks = []
        for page in pages:
            chunks = chunk_text(page["text"], source=file.filename, page_num=page["page_num"])
            all_chunks.extend(chunks)

        embedded = embed_chunks(all_chunks)
        add_to_store(embedded)

        results.append({
            "filename": file.filename,
            "pages_extracted": len(pages),
            "chunks_created": len(all_chunks),
            "status": "success"
        })

    return {
        "message": f"{len(files)} file(s) uploaded and extracted successfully.",
        "files": results
    }


@router.get("/documents")
async def list_documents():
    """
    Returns a list of all documents currently loaded in memory,
    along with vector store stats.
    """
    return {
        "documents": [
            {
                "filename": fname,
                "pages": len(pages)
            }
            for fname, pages in extracted_pages.items()
        ],
        "store": get_store_stats()
    }
