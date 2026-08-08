#!/usr/bin/env python3
"""Tiny OFAT arm runner (protocol.md). Trains a tiny model from scratch on a
chosen tokenized corpus with a chosen seq_len/batch, then measures val-loss +
Turkish/English grammar probes (+ BPC for the tokenizer arm). Drives the
production build_base_network + build_train_loop + sf_normuon (does NOT rewrite
the step loop). CPU-masked GPU only when the main run is stopped.

Run one arm:  PYTHONPATH=. python experiments/.../code/run_arm.py B0
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.data.tokenizer import MultrenizerTokenizer
from evolutionai.orchestration.wiring import build_base_network, build_train_loop
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

ROOT = Path("/home/cachyos/projects/evolutionai")
OUT = ROOT / "experiments/base_config_isolation/2026-07-05-tiny-ofat/results"
CUR = ROOT / "data"
ARCH = ROOT / "_archive/data/tokenized"
TARGET_TOKENS = 200_000_000

# Tiny arch shared by every arm (only tokenizer / seq / batch vary).
TINY = dict(dim=256, n_layers=6, n_heads=4, head_dim=64,
            factorized_emb_rank=0, ffn_mult=2, qk_norm=True)

ARMS = {
    #        data dir  seq   micro_batch accum  tokenizer
    "B0": dict(data=CUR,  seq=256,  mb=64, ac=4, tok="rebuild"),
    "A1": dict(data=ARCH, seq=256,  mb=64, ac=4, tok="multrenizer"),
    "A2": dict(data=CUR,  seq=256,  mb=8,  ac=4, tok="rebuild"),   # more steps
    "A3": dict(data=CUR,  seq=2048, mb=8,  ac=4, tok="rebuild"),   # long seq, iso-steps vs B0
}


def _tiny_spec(seq: int, mb: int, ac: int):
    spec = dataclasses.replace(
        BASE_RUN_SPEC, seq_len=int(seq), micro_batch=int(mb), accum_steps=int(ac),
        compile_model=False, **TINY,
    )
    return spec


# ---- minimal batched scorer (self-contained; no scripts import) ----------
class _Scorer:
    def __init__(self, net, encode, bos, seq_len, device):
        self.net, self.encode, self.bos, self.seq_len, self.device = net, encode, bos, int(seq_len), device

    @torch.no_grad()
    def many(self, texts, bs=32):
        seqs = []
        for t in texts:
            ids = self.encode(t)
            if self.bos is not None:
                ids = [self.bos] + ids
            seqs.append(ids[: self.seq_len])
        out = []
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i+bs]
            m = max(max((len(s) for s in ch), default=2), 2)
            b = torch.zeros((len(ch), m), dtype=torch.long, device=self.device)
            for r, s in enumerate(ch):
                if s:
                    b[r, :len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            lp = torch.log_softmax(self.net(b).float(), dim=-1)
            for r, s in enumerate(ch):
                n = len(s)
                if n < 2:
                    out.append(0.0); continue
                tgt = torch.tensor(s[1:n], dtype=torch.long, device=self.device)
                out.append(float(lp[r, :n-1].gather(1, tgt.unsqueeze(1)).sum()))
        return out


def _acc(scorer, pairs):
    g = scorer.many([p["good"] for p in pairs])
    b = scorer.many([p["bad"] for p in pairs])
    by = defaultdict(list)
    for p, gg, bb in zip(pairs, g, b):
        by[p["category"]].append(int(gg > bb))
    ok = sum(sum(v) for v in by.values()); n = sum(len(v) for v in by.values())
    return ok / max(n, 1), {c: sum(v)/len(v) for c, v in by.items()}


def _make_tokenizer(kind):
    if kind == "rebuild":
        tok = MultrenizerTokenizer(CUR / "tokenizer_assets")
        return (lambda t: tok.encode(t)), tok.special_token_ids.get("<s>")
    from transformers import AutoTokenizer
    m = AutoTokenizer.from_pretrained("fzengin18/multrenizer")
    return (lambda t: m.encode(t, add_special_tokens=False)), m.bos_token_id


def main(arm_name: str, max_steps: int | None) -> int:
    cfg = ARMS[arm_name]
    seq, mb, ac = cfg["seq"], cfg["mb"], cfg["ac"]
    spec = _tiny_spec(seq, mb, ac)
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to("cuda")
    n_params = int(net.num_params)
    print(f"[{arm_name}] tiny net: {n_params/1e6:.2f}M params, seq={seq} mb={mb} ac={ac} tok={cfg['tok']}", flush=True)

    optimizer = SFNorMuonFactory().build(
        net, lr=float(spec.lr), new_params=None, weight_decay=float(spec.weight_decay))
    train_corpus = MemmapCorpus(cfg["data"] / "data.bin", vocab_size=spec.vocab_size)
    train_corpus.set_seq_len(seq); train_corpus.batch_size = mb
    dev_corpus = MemmapCorpus(cfg["data"] / "dev.bin", vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(seq); dev_corpus.batch_size = mb
    loss_fn = CrossEntropyLoss()

    loop = build_train_loop(
        net=net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=loss_fn, grad_guard=NaNGuard(), device="cuda", val_corpus=dev_corpus,
        eval_every=0, perf_fast=True, amp_dtype="bf16", accum_steps=ac,
        checkpoint_blocks=True, telemetry_sink=None,
    )

    tps = mb * ac * seq
    total_steps = max_steps or (TARGET_TOKENS // tps)
    print(f"[{arm_name}] training {total_steps} steps x {tps} tok = {total_steps*tps/1e6:.0f}M tokens", flush=True)
    t0 = time.perf_counter()
    seg = loop.run_segment(steps=int(total_steps))
    dt = time.perf_counter() - t0
    train_loss = float(seg.loss_curve[-1]) if seg.loss_curve else float("nan")

    # ---- eval: val-loss (same-tokenizer arms) ----
    from evolutionai.training.fixed_val_stream import FixedValStream
    from evolutionai.runtime.precision import amp_dtype_for_name
    net.eval()
    vs = FixedValStream.create(dev_corpus, n_batches=20, batch_size=mb)
    val_loss = float(vs.evaluate(net, loss_fn=loss_fn, device="cuda",
                                 autocast_dtype=amp_dtype_for_name("bf16"), perf_fast=True))

    # ---- probes (arm tokenizer) ----
    encode, bos = _make_tokenizer(cfg["tok"])
    netf = net.float()
    scorer = _Scorer(netf, encode, bos, seq_len=max(seq, 256), device="cuda")
    gr = json.loads((CUR / "eval_probes/grammar_tr.json").read_text())
    g_pairs, g_by = _acc(scorer, gr["minimal_pairs"])
    tb = json.loads((CUR / "eval_minimal_pairs/turblimp.json").read_text())
    tb_acc, _ = _acc(scorer, tb["pairs"])
    bl = json.loads((CUR / "eval_minimal_pairs/blimp.json").read_text())
    bl_acc, _ = _acc(scorer, bl["pairs"])

    res = {
        "arm": arm_name, "tok": cfg["tok"], "seq": seq, "mb": mb, "ac": ac,
        "n_params_M": round(n_params/1e6, 2), "steps": int(seg.steps_used),
        "tokens_M": round(int(seg.steps_used)*tps/1e6, 1), "train_time_s": round(dt, 1),
        "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
        "grammar_pairs": round(g_pairs, 4), "turblimp": round(tb_acc, 4),
        "blimp": round(bl_acc, 4), "kisi_uyumu": round(g_by.get("kisi_uyumu", 0.0), 4),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm_name}.json").write_text(json.dumps(res, indent=2))
    print(f"[{arm_name}] DONE {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    arm = sys.argv[1]
    ms = int(sys.argv[2]) if len(sys.argv) > 2 else None
    sys.exit(main(arm, ms))
