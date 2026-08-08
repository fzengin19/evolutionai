import os
import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch

from .run_config import RunConfig
from .real_corpus import RealCorpus
from .tiny_decoder_lm import TinyDecoderLM
from .trainer import Trainer
from .evaluator import Evaluator

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO = Path(__file__).resolve().parents[3]
TRAIN_BIN = REPO / "data" / "data.bin"
DEV_BIN = REPO / "data" / "dev.bin"
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

VOCAB = 26112
EOS_ID = 2
ATTRACTOR_ARMS = {"attractor_pure_local", "attractor_vectorized"}
VALID_ARMS = ("softmax", "attractor_pure_local", "attractor_vectorized")

class RealLMBenchmark:
    """Benchmark class that parses CLI arguments and runs the two-arm LM experiment."""

    @staticmethod
    def longdoc_cache_path(path: Path, seq_len: int, region: int | None, pool_size: int, seed: int) -> Path:
        region_tag = "all" if region is None else str(region)
        return RESULTS / (
            f"real_lm_longdoc_{path.stem}_seq{seq_len}_region{region_tag}"
            f"_n{pool_size}_seed{seed}_eos{EOS_ID}.npz"
        )

    @classmethod
    def build_longdoc_pool(
        cls,
        path: Path,
        seq_len: int,
        region: int | None,
        *,
        pool_size: int,
        seed: int,
    ) -> tuple[np.ndarray, dict]:
        cache = cls.longdoc_cache_path(path, seq_len, region, pool_size, seed)
        if cache.exists():
            packed = np.load(cache, allow_pickle=False)
            info = json.loads(str(packed["info"].item()))
            info["cache_hit"] = True
            return packed["pool"].astype(np.int64, copy=False), info

        arr = np.memmap(path, dtype=np.uint16, mode="r")
        n = len(arr) if region is None else min(int(region), len(arr))
        eos_positions = []
        chunk = 64_000_000
        for offset in range(0, n, chunk):
            segment = np.asarray(arr[offset : min(offset + chunk, n)])
            eos_positions.append(np.where(segment == EOS_ID)[0].astype(np.int64) + offset)
        eos = np.concatenate(eos_positions) if eos_positions else np.empty(0, dtype=np.int64)
        starts = np.concatenate(([0], eos[:-1] + 1))
        valid_per_doc = eos - seq_len - starts + 1
        keep = valid_per_doc > 0
        starts = starts[keep]
        valid_per_doc = valid_per_doc[keep]
        if len(valid_per_doc) == 0:
            raise ValueError(f"no document-internal windows for seq_len={seq_len} in {path}")

        rng = np.random.default_rng(seed)
        probs = valid_per_doc / valid_per_doc.sum()
        docs = rng.choice(len(valid_per_doc), size=pool_size, replace=True, p=probs)
        offsets = (rng.random(pool_size) * valid_per_doc[docs]).astype(np.int64)
        pool = starts[docs] + offsets
        info = {
            "path": str(path),
            "seq_len": int(seq_len),
            "region_tokens": int(n),
            "total_docs": int(len(eos)),
            "docs_gt_seq": int(keep.sum()),
            "valid_start_share": float(valid_per_doc.sum() / max(1, n)),
            "pool_size": int(pool_size),
            "cache": str(cache),
            "cache_hit": False,
        }
        np.savez_compressed(cache, pool=pool.astype(np.int64), info=json.dumps(info))
        return pool.astype(np.int64), info

    @staticmethod
    def make_plan(pool: np.ndarray, batches: int, batch: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.choice(pool, size=(batches, batch), replace=True).astype(np.int64)

    @staticmethod
    def make_random_plan(max_start: int, batches: int, batch: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.integers(0, max_start + 1, size=(batches, batch), dtype=np.int64)

    @staticmethod
    def parse_seeds(text: str) -> list[int]:
        if "-" in text:
            left, right = text.split("-", 1)
            return list(range(int(left), int(right) + 1))
        return [int(part) for part in text.split(",") if part]

    @staticmethod
    def summarize(rows: list[dict]) -> dict:
        out = {}
        for arm in sorted({row["arm"] for row in rows}):
            selected = [row for row in rows if row["arm"] == arm]
            out[arm] = {}
            for key in [
                "final_noisy_tail_loss",
                "final_clean_tail_loss",
                "noisy_tail_loss_drop",
                "clean_tail_loss_drop",
                "tokens_per_sec",
                "peak_vram_mb",
            ]:
                vals = np.asarray([row[key] for row in selected], dtype=np.float64)
                out[arm][f"{key}_mean"] = float(vals.mean())
                out[arm][f"{key}_std"] = float(vals.std())
        return out

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--preflight", action="store_true")
        parser.add_argument("--require-cuda", action="store_true")
        parser.add_argument("--seeds", default="42-44")
        parser.add_argument("--arms", default="softmax,attractor_pure_local,attractor_vectorized")
        parser.add_argument("--window-mode", choices=["random", "longdoc"], default="random")
        parser.add_argument("--seq-len", type=int, default=512)
        parser.add_argument("--steps", type=int, default=1000)
        parser.add_argument("--batch", type=int, default=16)
        parser.add_argument("--micro-batch", type=int, default=4)
        parser.add_argument("--dim", type=int, default=256)
        parser.add_argument("--layers", type=int, default=4)
        parser.add_argument("--heads", type=int, default=8)
        parser.add_argument("--ffn-hidden", type=int, default=1024)
        parser.add_argument("--pool-dim", type=int, default=128)
        parser.add_argument("--eval-every", type=int, default=200)
        parser.add_argument("--val-batches", type=int, default=24)
        parser.add_argument("--aux-weight", type=float, default=0.05)
        parser.add_argument("--attractor-chunk", type=int, default=8)
        parser.add_argument("--attractor-gate", type=float, default=0.10)
        parser.add_argument("--prefix-fraction", type=float, default=0.5)
        parser.add_argument("--tail-noise-prob", type=float, default=0.25)
        parser.add_argument("--train-region", type=int, default=1_000_000_000)
        parser.add_argument("--train-pool-size", type=int, default=200_000)
        parser.add_argument("--val-pool-size", type=int, default=20_000)
        parser.add_argument("--k-wta", type=int, default=16)
        parser.add_argument("--output", type=Path, default=RESULTS / "real_lm_benchmark.json")
        args = parser.parse_args()

        # Build config
        if args.preflight:
            cfg = RunConfig(
                seq_len=min(args.seq_len, 128),
                dim=min(args.dim, 128),
                layers=min(args.layers, 2),
                heads=min(args.heads, 4),
                ffn_hidden=min(args.ffn_hidden, 384),
                pool_dim=min(args.pool_dim, 64),
                batch=min(args.batch, 4),
                micro_batch=min(args.micro_batch, 2),
                steps=min(args.steps, 4),
                eval_every=max(1, min(args.eval_every, 2)),
                val_batches=min(args.val_batches, 2),
                aux_weight=args.aux_weight,
                attractor_chunk=args.attractor_chunk,
                attractor_gate=args.attractor_gate,
                prefix_fraction=args.prefix_fraction,
                tail_noise_prob=args.tail_noise_prob,
                window_mode=args.window_mode,
                train_region=min(args.train_region, 50_000_000),
                train_pool_size=min(args.train_pool_size, 2000),
                val_pool_size=min(args.val_pool_size, 1000),
                k_wta=min(args.k_wta, 8),
            )
        else:
            cfg = RunConfig(
                seq_len=args.seq_len,
                dim=args.dim,
                layers=args.layers,
                heads=args.heads,
                ffn_hidden=args.ffn_hidden,
                pool_dim=args.pool_dim,
                batch=args.batch,
                micro_batch=args.micro_batch,
                steps=args.steps,
                eval_every=args.eval_every,
                val_batches=args.val_batches,
                aux_weight=args.aux_weight,
                attractor_chunk=args.attractor_chunk,
                attractor_gate=args.attractor_gate,
                prefix_fraction=args.prefix_fraction,
                tail_noise_prob=args.tail_noise_prob,
                window_mode=args.window_mode,
                train_region=args.train_region,
                train_pool_size=args.train_pool_size,
                val_pool_size=args.val_pool_size,
                k_wta=args.k_wta,
            )

        seeds = self.parse_seeds("42" if args.preflight else args.seeds)
        arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.require_cuda and device.type != "cuda":
            raise RuntimeError("CUDA was required but torch.cuda.is_available() is false")
            
        print(f"device={device} cfg={cfg} arms={arms} seeds={seeds}", flush=True)

        train_corpus = RealCorpus(TRAIN_BIN, cfg.seq_len, cfg.train_region)
        val_corpus = RealCorpus(DEV_BIN, cfg.seq_len, None)
        
        if cfg.window_mode == "longdoc":
            train_pool, train_info = self.build_longdoc_pool(TRAIN_BIN, cfg.seq_len, cfg.train_region, pool_size=cfg.train_pool_size, seed=1234)
            val_pool, val_info = self.build_longdoc_pool(DEV_BIN, cfg.seq_len, None, pool_size=cfg.val_pool_size, seed=5678)
        else:
            train_pool = np.empty(0, dtype=np.int64)
            val_pool = np.empty(0, dtype=np.int64)
            train_info = {"mode": "random", "max_start": int(train_corpus.max_start), "region_tokens": int(train_corpus.region)}
            val_info = {"mode": "random", "max_start": int(val_corpus.max_start), "region_tokens": int(val_corpus.region)}
            
        print(f"train_pool={train_info}", flush=True)
        print(f"val_pool={val_info}", flush=True)
        
        trainer = Trainer(cfg)
        rows = []
        
        for seed in seeds:
            torch.manual_seed(seed)
            ref = TinyDecoderLM(cfg, "softmax", cfg.ffn_hidden).to(device)
            ref_state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
            del ref
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if cfg.window_mode == "longdoc":
                train_plan = self.make_plan(train_pool, cfg.steps, cfg.batch, seed + 10_000)
                val_plan = self.make_plan(val_pool, cfg.val_batches, cfg.batch, seed + 20_000)
            else:
                train_plan = self.make_random_plan(train_corpus.max_start, cfg.steps, cfg.batch, seed + 10_000)
                val_plan = self.make_random_plan(val_corpus.max_start, cfg.val_batches, cfg.batch, seed + 20_000)
                
            for arm in arms:
                print(f"\nstart arm={arm} seed={seed}", flush=True)
                rows.append(
                    trainer.train(
                        arm,
                        seed,
                        train_corpus,
                        val_corpus,
                        train_plan,
                        val_plan,
                        ref_state,
                        device,
                    )
                )

        output = {
            "experiment": "neuromodulated_attractor_pool_real_lm_benchmark",
            "scope": "two-arm real-corpus GPU LM probe; compares softmax with active non-BP attractor memory",
            "config": json.loads(json.dumps(cfg.__dict__)),
            "device": str(device),
            "train_pool": train_info,
            "val_pool": val_info,
            "rows": rows,
            "summary": self.summarize(rows),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nwrote {args.output}", flush=True)
        print(json.dumps(output["summary"], indent=2), flush=True)

if __name__ == "__main__":
    RealLMBenchmark().run()
