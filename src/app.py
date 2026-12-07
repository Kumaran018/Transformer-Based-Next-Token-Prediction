"""FastAPI web playground for interactive next-token prediction and attention inspection."""

from __future__ import annotations

from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.generate import generate_text, load_checkpoint, predict_next_tokens
from src.tokenizer import format_token_for_display

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Transformer Next-Token Prediction Playground")
_STATE: dict = {}


class PredictRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    top_k: int = Field(8, ge=1, le=30)
    temperature: float = Field(1.0, gt=0.0, le=5.0)
    layer: int = Field(0, ge=0)
    head: int = Field(0, ge=0)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(40, ge=1, le=200)
    temperature: float = Field(0.8, gt=0.0, le=5.0)
    top_k: int = Field(20, ge=1, le=100)
    top_p: float = Field(0.95, gt=0.0, le=1.0)


def _get_loaded():
    if "model" not in _STATE:
        model, tokenizer, ckpt, device = load_checkpoint("checkpoints")
        _STATE["model"] = model
        _STATE["tokenizer"] = tokenizer
        _STATE["checkpoint"] = ckpt
        _STATE["device"] = device
    return (
        _STATE["model"],
        _STATE["tokenizer"],
        _STATE["checkpoint"],
        _STATE["device"],
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/info")
def model_info() -> dict:
    try:
        model, _, ckpt, _ = _get_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "model_config": model.config.to_dict(),
        "parameter_count": model.count_parameters(),
        "best_val_loss": ckpt.get("best_val_loss"),
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict:
    try:
        model, tokenizer, _, device = _get_loaded()
        candidates = predict_next_tokens(
            model,
            tokenizer,
            req.prompt,
            device,
            top_k=req.top_k,
            temperature=req.temperature,
        )
        encoded = tokenizer.encode(req.prompt)[-min(24, model.config.block_size) :]
        idx = torch.tensor([encoded], dtype=torch.long, device=device)
        _, attentions = model.inspect_attentions(idx)
        layer = min(req.layer, len(attentions) - 1)
        head = min(req.head, attentions[layer].size(1) - 1)
        matrix = attentions[layer][0, head].detach().cpu().tolist()
        tokens = [
            format_token_for_display(tokenizer.token_to_str(tid))
            for tid in encoded
        ]
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "candidates": candidates,
        "tokens": tokens,
        "attention": matrix,
    }


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict:
    try:
        model, tokenizer, _, device = _get_loaded()
        return generate_text(
            model,
            tokenizer,
            req.prompt,
            device,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=False)
