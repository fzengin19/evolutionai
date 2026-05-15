"""CLI runner for the Faz 3 vanilla training loop.

Usage examples:
  # 100-step smoke
  python scripts/run_train.py --steps 100 --val-every 50 --ckpt-every 0 --run-name smoke

  # Full 5000-step V0 run
  python scripts/run_train.py --steps 5000 --val-every 100 --ckpt-every 1000 --run-name v0_genesis
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


from mind.config import MODEL, PATHS
from mind.data.corpus import MemmapCorpus
from mind.model.mind_model import MindModel
from mind.training.engine import EngineConfig, train


def _build_model() -> torch.nn.Module:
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
    )
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def _cli_progress(p) -> None:
    if p.step % max(1, p.cfg.get("log_every", 10)) != 0 and p.phase == "training":
        return
    fields = [
        f"step={p.step}/{p.cfg.get('total_steps')}",
        f"phase={p.phase}",
        f"loss={p.train_loss:.4f}" if p.train_loss == p.train_loss else "loss=nan",
        f"val={p.val_loss:.4f}" if p.val_loss == p.val_loss else "val=—",
        f"lr={p.lr:.2e}",
        f"gnorm={p.grad_norm:.3f}",
        f"scale={p.grad_scale:.0f}",
        f"underflow={p.underflow_skipped}",
        f"tok/s={p.tokens_per_sec:.0f}",
    ]
    print(" ".join(fields), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--decay-steps", type=int, default=0)  # 0 → 10% of total
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--ckpt-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="v0_smoke")
    parser.add_argument("--train-bin", default="data/tokenized/tr_dev.bin")
    parser.add_argument("--val-bin", default="data/tokenized/en_dev.bin")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available — Faz 3 requires GPU.", file=sys.stderr)
        return 1

    train_corpus = MemmapCorpus(_PROJECT_ROOT / args.train_bin, seq_len=args.seq_len)
    val_corpus = MemmapCorpus(_PROJECT_ROOT / args.val_bin, seq_len=args.seq_len)
    print(f"train corpus: {train_corpus.summary()}", flush=True)
    print(f"val corpus:   {val_corpus.summary()}", flush=True)

    model = _build_model()
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params on {next(model.parameters()).device}",
          flush=True)

    cfg = EngineConfig(
        total_steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        peak_lr=args.lr,
        warmup_steps=min(args.warmup_steps, max(1, args.steps // 2)),
        decay_steps=args.decay_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        val_every=args.val_every,
        val_batches=args.val_batches,
        ckpt_every=args.ckpt_every,
        log_every=args.log_every,
        seed=args.seed,
        run_name=args.run_name,
    )
    ckpt_dir = PATHS.checkpoints / "runs" / args.run_name
    t0 = time.time()
    progress = train(model, train_corpus, val_corpus, cfg, ckpt_dir, cb=_cli_progress)
    elapsed = time.time() - t0

    print("\n--- FINAL ---", flush=True)
    print(json.dumps({
        "phase": progress.phase,
        "step": progress.step,
        "error": progress.error,
        "train_loss": progress.train_loss,
        "val_loss": progress.val_loss,
        "elapsed_s": round(elapsed, 1),
        "ckpt_path": progress.ckpt_path,
        "underflow_skipped": progress.underflow_skipped,
    }, indent=2))
    return 0 if progress.phase == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
