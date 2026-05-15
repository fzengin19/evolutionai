"""Faz 2a smoke verification — tokenizer load + round-trip.

Six checks (run via CLI or POST /api/tokenizer/smoke):
  1. Tokenizer loads from `tokenizer/v2/`.
  2. Vocab sizes fit under the model's 26,112-aligned slot (master plan §8.3).
  3. Required special tokens are all present with valid IDs.
  4. Turkish round-trip preserves a representative sentence.
  5. English round-trip preserves a representative sentence.
  6. Chat template renders a 3-turn system/user/assistant exchange.

Returns the same dict shape as `verify_v0.run_all()` so the web shell can
reuse its renderer.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# Master plan model.vocab_size — model's embedding allocates this many slots.
# Tokenizer's effective vocab MUST be ≤ this.
MODEL_VOCAB_SIZE = 26112

# Sample sentences (cover punctuation, diacritics, mixed content).
TR_SENTENCE = (
    "Merhaba dünya, bugün hava nasıl? Türkçe karakterler: ç, ş, ğ, ü, ö, ı."
)
EN_SENTENCE = (
    "Hello world, the quick brown fox jumps over 3 lazy dogs. Numbers: 42, 3.14."
)


def _check(name: str):
    def deco(fn):
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                ok, detail, extra = fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                ok = False
                detail = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc(limit=3)
                extra = {}
            return {
                "name": name,
                "ok": bool(ok),
                "detail": str(detail),
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                **({"extra": extra} if extra else {}),
            }
        return wrapper
    return deco


@_check("load")
def check_load():
    from mind.data.tokenizer import load_tokenizer
    tok = load_tokenizer()
    return True, f"{tok.__class__.__name__} loaded from tokenizer/v2/", {}


@_check("vocab_fits_model")
def check_vocab_fits_model():
    from mind.data.tokenizer import vocab_info
    info = vocab_info()
    total = info["vocab_size_total"]
    ok = total <= MODEL_VOCAB_SIZE
    headroom = MODEL_VOCAB_SIZE - total
    return ok, (
        f"tokenizer total={total}, model vocab={MODEL_VOCAB_SIZE}, "
        f"headroom={headroom} ({'OK' if ok else 'OVERFLOW'})"
    ), info


@_check("required_specials")
def check_required_specials():
    from mind.data.tokenizer import REQUIRED_SPECIALS, vocab_info
    info = vocab_info()
    specials = info["specials"]
    unk_id = info["unk_token_id"]
    # A required special is "missing" if it has no ID, or it collapses to <unk>
    # but isn't <unk> itself.
    missing = []
    for t in REQUIRED_SPECIALS:
        tid = specials.get(t)
        if tid is None or (tid == unk_id and t != "<unk>"):
            missing.append(t)
    ok = not missing
    detail = f"{len(REQUIRED_SPECIALS)} required specials" + (
        f", missing={missing}" if missing else ", all present"
    )
    return ok, detail, {"specials": specials, "missing": missing}


@_check("turkish_round_trip")
def check_turkish_round_trip():
    from mind.data.tokenizer import decode, encode
    ids = encode(TR_SENTENCE, add_bos=False)
    decoded = decode(ids, skip_special_tokens=True).strip()
    target = TR_SENTENCE.strip()
    ok = decoded == target
    detail = (
        f"tokens={len(ids)}, round-trip {'OK' if ok else 'DIFFERS'}\n"
        f"  in:  {target!r}\n  out: {decoded!r}"
    )
    return ok, detail, {"input": target, "output": decoded, "token_count": len(ids)}


@_check("english_round_trip")
def check_english_round_trip():
    from mind.data.tokenizer import decode, encode
    ids = encode(EN_SENTENCE, add_bos=False)
    decoded = decode(ids, skip_special_tokens=True).strip()
    target = EN_SENTENCE.strip()
    ok = decoded == target
    detail = (
        f"tokens={len(ids)}, round-trip {'OK' if ok else 'DIFFERS'}\n"
        f"  in:  {target!r}\n  out: {decoded!r}"
    )
    return ok, detail, {"input": target, "output": decoded, "token_count": len(ids)}


@_check("chat_template_render")
def check_chat_template_render():
    from mind.data.tokenizer import apply_chat
    messages = [
        {"role": "system", "content": "Sen yardımcı bir asistansın."},
        {"role": "user", "content": "Selam, kuark nedir?"},
        {"role": "assistant", "content": "Kuark, maddenin en küçük yapı taşlarından biridir."},
    ]
    rendered = apply_chat(messages, add_generation_prompt=False)
    must_have = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")
    missing = [m for m in must_have if m not in rendered]
    ok = not missing
    preview = rendered.replace("\n", "\\n")[:200]
    detail = (
        f"rendered {len(rendered)} chars, tags {'all present' if ok else f'missing {missing}'}\n"
        f"  preview: {preview}"
    )
    return ok, detail, {"rendered_preview": rendered[:400], "length": len(rendered)}


def run_all() -> dict[str, Any]:
    info: dict[str, Any] = {"checks": [], "all_ok": False, "summary": ""}
    try:
        # Eager import surfaces transformers/tokenizers issues at preflight.
        from mind.data.tokenizer import load_tokenizer  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        info["checks"] = [{
            "name": "import_tokenizer",
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": 0.0,
        }]
        info["summary"] = "0/6 — tokenizer import failed"
        return info

    checks = [
        check_load(),
        check_vocab_fits_model(),
        check_required_specials(),
        check_turkish_round_trip(),
        check_english_round_trip(),
        check_chat_template_render(),
    ]
    info["checks"] = checks
    passed = sum(1 for c in checks if c["ok"])
    info["all_ok"] = passed == len(checks)
    info["summary"] = f"{passed}/{len(checks)} checks passed"
    return info


def main() -> int:
    import json
    result = run_all()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
