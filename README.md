# Mini AI Factory (Kubernetes-Ready Architecture)

A lightweight, modular AI Factory inspired by NVIDIA’s AI-factory design principles.  
This project demonstrates a fully-working microservice pipeline for retrieval-augmented generation (RAG), designed to eventually scale into GPU-accelerated, container-based, and Kubernetes-orchestrated deployments.

Built by **Dre Asprilla**.

---

## 🚀 Overview

This project implements a minimal but real AI Factory with **three independent microservices**:

### **1. RAG Service (`rag-service/`)**
- Simple in-memory document store  
- Semantic context retrieval  
- `/retrieve` endpoint returning relevant snippets  

### **2. Model Service (`model-service/`)**
- HuggingFace Transformers model (GPT-2)  
- Accelerated using **Apple MPS**  
- `/generate` endpoint returning model output  

### **3. API Gateway (`api-gateway/`)**
- Orchestrates RAG + Model  
- `/chat` endpoint  
- Provides an interface similar to a small LLM system  

Each service is fully isolated, runs independently, and communicates over HTTP—mirroring large-scale architectures used in real AI factory deployments.

---

## 🧠 Architecture Diagram

     ┌───────────────────────────┐
     │       API Gateway         │
     │     /chat (FastAPI)       │
     └─────────────┬─────────────┘
                   │
     ┌─────────────┴─────────────┐
     │                           │
┌───────────────┐ ┌────────────────┐
│ RAG Service │ │ Model Service │
│ /retrieve │ │ /generate │
│ (context) │ │ (GPT-2, MPS) │
└───────────────┘ └────────────────┘
    Localhost Microservices → Future: Docker → K8s

This mirrors the “AI factory” pattern:  
**ingest → retrieve → generate → serve**.

---

## 🛠️ Running Locally

### **Prereqs**
- Python 3.11+
- macOS with M1/M2/M3 (MPS acceleration)
- `uvicorn`
- `pip`

---

### **1. Clone the repo**

```bash
git clone git@github.com:B1tchrunch/mini-ai-factory-k8s.git
cd mini-ai-factory-k8s

python3 -m venv .venv
source .venv/bin/activate

cd rag-service
uvicorn app:app --reload --port 8002

cd model-service
uvicorn app:app --reload --port 8001

cd api-gateway
uvicorn app:app --reload --port 8000

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is an AI factory?"}'
