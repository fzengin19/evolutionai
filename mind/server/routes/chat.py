"""Chat inference route."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from mind.config import MODEL, PATHS, RUNTIME


router = APIRouter()


class ChatRequest(BaseModel):
    messages: list[dict[str, str]] = Field(default_factory=list)
    run_name: str | None = None
    checkpoint_path: str | None = None
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95


@router.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    ckpt = Path(req.checkpoint_path) if req.checkpoint_path else _latest_checkpoint(req.run_name)
    if ckpt is None or not ckpt.exists():
        raise HTTPException(status_code=404, detail="checkpoint not found")

    from mind.data.tokenizer import apply_chat, decode, encode, load_tokenizer
    from mind.inference.generate import generate

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(str(ckpt), str(device))
    tok = load_tokenizer()
    prompt = apply_chat(req.messages, add_generation_prompt=True)
    ids = encode(prompt, add_bos=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(
        model,
        input_ids,
        max_new_tokens=max(1, int(req.max_new_tokens)),
        temperature=max(0.0, float(req.temperature)),
        top_k=max(0, int(req.top_k)),
        top_p=min(1.0, max(0.0, float(req.top_p))),
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    new_ids = out[0, input_ids.size(1):].detach().cpu().tolist()
    return {
        "checkpoint_path": str(ckpt),
        "prompt_tokens": len(ids),
        "generated_tokens": len(new_ids),
        "text": decode(new_ids, skip_special_tokens=True),
    }


def _latest_checkpoint(run_name: str | None) -> Path | None:
    run = run_name or RUNTIME.run_name
    run_dir = PATHS.checkpoints / "runs" / run
    if not run_dir.exists():
        return None
    ckpts = list(run_dir.glob("ckpt_step_*.pt"))
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: int(p.stem.split("_")[-1]))


@lru_cache(maxsize=2)
def _load_model(checkpoint_path: str, device_name: str):
    from mind.model.mind_model import MindModel
    from mind.training.checkpoint import preload_model

    device = torch.device(device_name)
    model = MindModel(
        vocab_size=MODEL.vocab_size,
        dim=MODEL.dim,
        n_layers=MODEL.n_layers,
        n_heads=MODEL.n_heads,
        head_dim=MODEL.head_dim,
        ffn_mult=MODEL.ffn_mult,
        max_seq_len=MODEL.max_seq_len,
        tied_embeddings=MODEL.tied_embeddings,
        position_kind=MODEL.position_kind,
        attention_kind=MODEL.attention_kind,
        ffn_kind=MODEL.ffn_kind,
        norm_kind=MODEL.norm_kind,
        cross_layer_kind=MODEL.cross_layer_kind,
    ).to(device)
    preload_model(checkpoint_path, model, map_location=device)
    model.eval()
    return model
