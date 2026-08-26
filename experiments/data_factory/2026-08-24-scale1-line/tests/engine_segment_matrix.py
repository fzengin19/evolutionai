"""The fixed-seed segments the engine window (protocol section 2.5) is judged on.

Protocol phase A-2. The named engine exception permits four observation-only
additions inside `evolutionai/`, and it is accepted on exactly one proof: a
fixed-seed segment must produce a BYTE-IDENTICAL loss curve before and after.
Not close -- identical. A curve that moves means the change is reverted.

This module owns the segments so that the baseline generator and the assertion
test cannot drift apart by running two slightly different things. It is a
plain module, not a test, and it imports nothing from any other experiment.

Why these configurations and not one:

* `schedule_free` versus scheduled -- the schedule-free path skips the LR
  clobber entirely (`schedule is None`), so it exercises a genuinely different
  branch of `run_segment`. Measured: the two produce different curves, so the
  distinction is real rather than decorative.
* observer attached versus detached -- the pre-projection gate read is
  CONDITIONAL on an attached observer, which makes these two different code
  paths after the change. Both must be bit-identical to their own baseline,
  and a production segment (no observer) must remain untouched.

Determinism was verified on the real device before this file was written:
every configuration below reproduced its curve exactly across repeated runs,
which is what makes an equality assertion legitimate rather than flaky.
"""
from __future__ import annotations

from pathlib import Path

import torch

from evolutionai.data.corpus import MemmapCorpus
from evolutionai.model.network import MindNetwork
from evolutionai.orchestration.wiring import build_train_loop
from evolutionai.training.grad_guard import NaNGuardImpl
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.training.schedule.wsd import Wsd

REPO_ROOT = Path(__file__).resolve().parents[4]
DEV_TOKENS = REPO_ROOT / "data" / "dev.bin"

VOCAB_SIZE = 26_112
SEQ_LEN = 128
DIM = 64
N_HEADS = 2
BATCH_SIZE = 4
STEPS = 8
SEED = 0

#: Every configuration the A-2 gate compares. Keys are the baseline's keys, so
#: renaming one invalidates the baseline loudly instead of silently.
CONFIGURATIONS: tuple[tuple[str, bool, bool], ...] = (
    ("scheduled_no_observer", False, False),
    ("scheduled_with_observer", False, True),
    ("schedule_free_no_observer", True, False),
    ("schedule_free_with_observer", True, True),
)


def corpus_available() -> bool:
    """Whether the real token corpus is present. H13: no CPU stand-in."""
    return DEV_TOKENS.exists()


def run_segment(*, schedule_free: bool, attach_observer: bool) -> list[str]:
    """One fixed-seed segment. Returns the loss curve as exact decimal strings.

    Strings rather than floats on purpose: the comparison must be on the
    stored bytes, and a float round-tripped through JSON invites a reader to
    later relax the assertion to a tolerance. There is no tolerance here.
    """
    torch.manual_seed(SEED)
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=N_HEADS,
        head_dim=DIM // N_HEADS,
    ).cuda()

    corpus = MemmapCorpus(DEV_TOKENS, vocab_size=VOCAB_SIZE)
    corpus.set_seq_len(SEQ_LEN)
    corpus.set_batch_size(BATCH_SIZE)

    if schedule_free:
        optimizer = SFNorMuonFactory().build(net, lr=1e-4, new_params=None)
        schedule = None
    else:
        optimizer = AdamWFactory().build(net, lr=1e-4, new_params=None)
        schedule = Wsd(max_lr=1e-4, warmup=1, total_steps=64)

    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    observed: list[object] = []
    hook = observed.append if attach_observer else None
    result = loop.run_segment(steps=STEPS, on_progress=hook)
    return [repr(float(value)) for value in result.loss_curve]


def run_all() -> dict[str, list[str]]:
    """Every configuration's curve, keyed for comparison against the baseline."""
    return {
        name: run_segment(schedule_free=sf, attach_observer=obs)
        for name, sf, obs in CONFIGURATIONS
    }
