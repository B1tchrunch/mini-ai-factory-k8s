from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "gpt2"

# Choose device: M1 => try MPS, else CPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

app = FastAPI(title="Mini AI Factory - Model Service")


class GenerateRequest(BaseModel):
    prompt: str
    context: List[str] | None = None
    max_new_tokens: int = 64


class GenerateResponse(BaseModel):
    generated_text: str
    device: str


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    # Build full prompt with context + question
    context_text = "\n".join(req.context or [])
    full_prompt = f"Context:\n{context_text}\n\nQuestion:\n{req.prompt}\n\nAnswer:"

    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = text[len(full_prompt):].strip()

    return GenerateResponse(
        generated_text=answer,
        device=str(device),
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok", "device": str(device)}

