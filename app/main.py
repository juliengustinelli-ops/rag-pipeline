from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="RAG Pipeline", version="1.0.0")

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


# Router imports must come after load_dotenv() — modules create Mistral clients on import,
# which read MISTRAL_API_KEY from the environment. Loading routers first would fail.
from app.ingestion import router as ingestion_router
from app.query import router as query_router

app.include_router(ingestion_router, tags=["Ingestion"])
app.include_router(query_router, tags=["Query"])
