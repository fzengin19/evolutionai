"""Measure the NOISE FLOOR of max_loss_spike at scale-1 geometry.

The dock in this line is function-preserving (gate init 1e-4), so a docked
candidate starts at exactly the base's loss. Anything above it during the
probe is therefore TRAINING-induced -- there is no docking shock to absorb,
which is what the old parallel-lego bound was sized for.

To set the bound honestly we need to know how far the loss wanders on its own,
with no growth at all. That is what this measures: the base training normally,
and for each ranking horizon, max(loss_t - loss_0) over the first N steps. A
spike bound below that floor would quarantine healthy candidates for ordinary
batch-to-batch variation.
"""
import json, sys
import torch

sys.path.insert(0, "/home/cachyos/projects/evolutionai")
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.model.network import MindNetwork
from evolutionai.orchestration.wiring import build_train_loop
from evolutionai.training.grad_guard import NaNGuardImpl
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.schedule.wsd import Wsd

VOCAB = 32000
SEQ = 256
MICRO = 64
HORIZONS = [50, 125, 400, 1000]
TOTAL = max(HORIZONS)

results = {}
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    net = MindNetwork(
        dim=192, vocab_size=VOCAB, max_seq_len=SEQ, n_blocks=7,
        position_kind="rope", attention_kind="softmax", ffn_kind="swiglu",
        norm_kind="pre_rms", cross_kind="none", n_heads=6, head_dim=32,
    ).cuda()
    corpus = MemmapCorpus("/home/cachyos/projects/evolutionai/data/data.bin", vocab_size=VOCAB)
    corpus.set_seq_len(SEQ)
    corpus.set_batch_size(MICRO)
    opt = AdamWFactory().build(net, lr=3e-4, new_params=None)
    loop = build_train_loop(
        net=net, corpus=corpus, optimizer=opt,
        schedule=Wsd(max_lr=3e-4, warmup=10, total_steps=TOTAL + 1500),
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuardImpl(), device="cuda",
    )
    # Warm up first. A dock happens at a STALL, not at initialisation: the
    # base has been training for a long time, the loss is flat, and what is
    # left is batch-to-batch wander. Measuring from a fresh random net would
    # measure the initial descent instead, which is not the regime the health
    # gate ever sees.
    WARMUP = 1500
    loop.run_segment(steps=WARMUP)
    losses = []
    loop.run_segment(steps=TOTAL, on_progress=lambda s: losses.append(float(s.loss)))
    base = losses[0]
    results[seed] = {
        str(h): max(v - base for v in losses[:h]) for h in HORIZONS
    }
    results[seed]["params"] = sum(p.numel() for p in net.parameters())
    results[seed]["dock_loss"] = base
    results[seed]["final_loss"] = losses[-1]
    print(seed, json.dumps(results[seed]), flush=True)

print("FINAL", json.dumps(results))
