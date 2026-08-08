#!/usr/bin/env python3
"""CPU/GPU inference entrypoint for the frozen-spec base model.

Loads a base-run checkpoint into a fresh ``build_base_network`` shell and
samples continuations with the injected ``SamplingGenerator``. The model
is a RAW language model (no instruction tuning), so this is plain
continuation, not chat -- see ``evolutionai.inference.chat.ChatSession``
for the thin multi-turn wrapper.

Device policy (faz11-12 plan D-E): defaults to CPU so a live training run
keeps the GPU to itself. Pass ``--device cuda`` only when training is idle.

Usage::

    python scripts/infer.py --prompt "Merhaba dunya"
    python scripts/infer.py --ckpt runs/base/main/checkpoints/ckpt.pt \\
        --prompt "Istanbul" --max-new-tokens 80

Real Turkish prompts (with diacritics) are passed on the command line;
this file stays ASCII to satisfy the naming gate.

With no ``--ckpt`` the newest checkpoint under
``runs/base/main/checkpoints`` is used automatically.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.core.interfaces.inference import SamplingSpec
from evolutionai.data.tokenizer import MultrenizerTokenizer
from evolutionai.inference.generate import SamplingGenerator
from evolutionai.training.checkpoint import AtomicCheckpointStore

DEFAULT_CKPT_DIR = Path("runs/base/main/checkpoints")
TOKENIZER_ASSETS = Path("data/tokenizer_assets")
CLOSING_CKPT_NAME = "ckpt.pt"


def newest_checkpoint(ckpt_dir: Path) -> Path | None:
    """Newest checkpoint in ``ckpt_dir`` (periodic or closing), by mtime."""
    periodic = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    closing = ckpt_dir / CLOSING_CKPT_NAME
    candidates = list(periodic)
    if closing.exists():
        candidates.append(closing)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample continuations from a base-run checkpoint.",
    )
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="Checkpoint path (default: newest in runs/base/main/checkpoints).")
    parser.add_argument("--prompt", type=str, action="append", default=None,
                        help="Prompt text (repeatable). Defaults to a small Turkish probe set.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="cpu (default; safe while training runs) or cuda.")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    # Defaults are tuned for a small, early-training model (community small-LM
    # recipes -- SmolLM3 / Qwen-3 / Gemma-3 -- plus the two repetition controls
    # this model empirically needs): lower temperature keeps a hallucination-
    # prone model coherent; top-k + nucleus prune the long tail; the n-gram ban
    # and repetition penalty together kill both hard and soft loops.
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-repeat-ngram", type=int, default=3,
                        help="Hard-ban repeating any n-gram of this size (0 = off).")
    parser.add_argument("--repetition-penalty", type=float, default=1.15,
                        help="Soft down-weight of already-seen tokens (1.0 = off).")
    parser.add_argument("--no-bos", action="store_true",
                        help="Do not prepend the <s> begin-of-sequence token.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, spec: BaseRunSpec = BASE_RUN_SPEC) -> int:
    args = parse_args(argv)

    ckpt = args.ckpt if args.ckpt is not None else newest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt is None or not Path(ckpt).exists():
        print(f"infer: no checkpoint found (looked in {DEFAULT_CKPT_DIR}).", file=sys.stderr)
        return 2
    if args.device == "cuda" and not torch.cuda.is_available():
        print("infer: --device cuda requested but CUDA is unavailable.", file=sys.stderr)
        return 3

    from evolutionai.orchestration.wiring import build_base_network

    net = build_base_network(spec)
    store = AtomicCheckpointStore()
    restored = store.load(path=Path(ckpt), net=net, optim=None, scaler=None)
    step = int(restored.get("step", 0))
    # CPU inference in float32: the checkpoint stores bf16-trained weights,
    # but bf16 elementwise ops are slow/patchy on CPU and the mamba2 fallback
    # is numerically happier in float32.
    net = net.to(args.device).float().eval()

    tokenizer = MultrenizerTokenizer(TOKENIZER_ASSETS)
    eos_id = tokenizer.special_token_ids.get("</s>")
    bos_id = tokenizer.special_token_ids.get("<s>")
    generator = SamplingGenerator(
        net=net, max_seq_len=int(spec.seq_len), device=args.device, eos_id=eos_id,
    )
    sampling = SamplingSpec(
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_k=int(args.top_k),
        top_p=float(args.top_p),
        seed=int(args.seed),
        no_repeat_ngram=int(args.no_repeat_ngram),
        repetition_penalty=float(args.repetition_penalty),
    )

    # ASCII fallback probes (naming gate bans diacritics in-file); pass
    # richer Turkish prompts with --prompt on the command line.
    prompts = args.prompt or [
        "Merhaba",
        "Istanbul",
        "Bir zamanlar",
        "Bugun hava",
    ]
    print(f"# checkpoint: {ckpt}  (step {step})")
    print(f"# device={args.device} float32  vocab={tokenizer.vocab_size}  "
          f"eos={eos_id} bos={bos_id}")
    print(f"# sampling: T={sampling.temperature} top_k={sampling.top_k} "
          f"top_p={sampling.top_p} max_new={sampling.max_new_tokens}\n")
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        if not args.no_bos and bos_id is not None:
            ids = [bos_id] + ids
        out_ids = generator.generate(ids, spec=sampling)
        completion = tokenizer.decode(out_ids)
        print(f"[PROMPT] {prompt}")
        print(f"[OUTPUT] {completion}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
