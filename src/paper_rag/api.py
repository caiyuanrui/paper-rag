"""FastAPI server: upload, index, and chat endpoints."""

import json
import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from paper_rag.agents.main_agent import run_streaming
from paper_rag.indexing.indexer import Indexer

logger = logging.getLogger(__name__)

PAPERS_DIR = Path("./papers")

app = FastAPI(title="paper-rag")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/papers")
async def list_papers() -> dict:
    return {"papers": Indexer().list_papers()}


@app.post("/api/papers/upload")
async def upload_paper(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    dest = PAPERS_DIR / file.filename

    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        n = Indexer().index_file(str(dest))
    except Exception as e:
        logger.exception("Indexing failed for %s", dest)
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    return {"filename": file.filename, "chunks": n}


class ChatRequest(BaseModel):
    query: str
    thread_id: str = "default"


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    async def event_stream():
        try:
            async for token in run_streaming(request.query, request.thread_id):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
