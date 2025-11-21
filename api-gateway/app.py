from fastapi import FastAPI
from pydantic import BaseModel
import httpx
import os

app = FastAPI(title="Mini AI Factory - API Gateway")

RAG_SERVICE_URL = os.getenv("RAG_SERVICE_URL", "http://localhost:8002")
MODEL_SERVICE_URL = os.getenv("MODEL_SERVICE_URL", "http://localhost:8001")


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    query: str
    context: list[str]
    answer: str
    model_device: str | None = None


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1) Call RAG service
        rag_resp = await client.post(
            f"{RAG_SERVICE_URL}/retrieve",
            json={"query": req.query, "top_k": 3},
        )
        rag_resp.raise_for_status()
        rag_data = rag_resp.json()
        context_snippets = rag_data.get("results", [])

        # 2) Call model service with prompt + context
        model_resp = await client.post(
            f"{MODEL_SERVICE_URL}/generate",
            json={
                "prompt": req.query,
                "context": context_snippets,
                "max_new_tokens": 80,
            },
        )
        model_resp.raise_for_status()
        model_data = model_resp.json()
        answer = model_data.get("generated_text", "")
        model_device = model_data.get("device")

    return ChatResponse(
        query=req.query,
        context=context_snippets,
        answer=answer,
        model_device=model_device,
    )


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}

