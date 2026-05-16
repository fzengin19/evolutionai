"""Tokenizer routes."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field


_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


router = APIRouter()


class EncodeRequest(BaseModel):
    text: str
    add_bos: bool = True


class DecodeRequest(BaseModel):
    ids: list[int]
    skip_special_tokens: bool = False


class ChatTemplateRequest(BaseModel):
    messages: list[dict[str, str]] = Field(default_factory=list)
    add_generation_prompt: bool = False


@router.post("/smoke")
def tokenizer_smoke() -> dict[str, Any]:
    """Run the 6-check tokenizer smoke (load + vocab + specials + round-trip + chat)."""
    import verify_tokenizer  # type: ignore[import-not-found]
    return verify_tokenizer.run_all()


@router.post("/encode")
def tokenizer_encode(req: EncodeRequest) -> dict[str, Any]:
    from mind.data.tokenizer import encode

    ids = encode(req.text, add_bos=req.add_bos)
    return {"ids": ids, "count": len(ids)}


@router.post("/decode")
def tokenizer_decode(req: DecodeRequest) -> dict[str, Any]:
    from mind.data.tokenizer import decode

    return {"text": decode(req.ids, skip_special_tokens=req.skip_special_tokens)}


@router.get("/vocab")
def tokenizer_vocab() -> dict[str, Any]:
    from mind.data.tokenizer import vocab_info

    return vocab_info()


@router.post("/chat-template")
def tokenizer_chat_template(req: ChatTemplateRequest) -> dict[str, Any]:
    from mind.data.tokenizer import apply_chat

    text = apply_chat(req.messages, add_generation_prompt=req.add_generation_prompt)
    return {"text": text}
