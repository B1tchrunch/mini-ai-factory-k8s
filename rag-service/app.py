from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Mini AI Factory - RAG Service")

# Tiny hardcoded corpus for now
DOCUMENTS = [
    "An AI factory orchestrates data, models, and compute to deliver AI at scale.",
    "GPUs accelerate deep learning and large language models.",
    "Kubernetes is commonly used to orchestrate containerized AI workloads.",
    "NVIDIA GPUs are standard in high performance computing clusters."
]

class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 3

class RetrieveResponse(BaseModel):
    query: str
    results: List[str]

@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    # For now: just return the first top_k docs (we’ll make it smarter later)
    results = DOCUMENTS[: req.top_k]
    return RetrieveResponse(query=req.query, results=results)

@app.get("/healthz")
def healthz():
    return {"status": "ok", "documents": len(DOCUMENTS)}

