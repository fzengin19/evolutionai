"""This experiment's composition root. One file, as the repository's rule says.

`evolutionai/orchestration/wiring.py` is the package's own root and is not
touched: the rule is mirrored here rather than reached into. Every object named
in `preregistration_d.md` section 3 is constructed here and nowhere else, and
nothing outside that table is constructed at all.

One translation is recorded rather than hidden. D names
`evolutionai.config.model.ModelConfig` as the architecture config, and
`ModelBuilder.build` takes a `KuarkConfig`. The `ModelConfig` is still the
object that carries the contract's numbers; `_kuark` copies them across field
by field, and `ffn_mult` is stated explicitly because `KuarkConfig` also
carries an unused `ffn_hidden_dim` whose default of 2048 would be 16x the
width at `size_a`.
"""

from __future__ import annotations

from dataclasses import dataclass

from evolutionai.config.model import ModelConfig
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.runtime.determinism import set_best_effort_determinism
from evolutionai.training.checkpoint import AtomicCheckpointStore
from evolutionai.training.evaluator import EvalDriver
from evolutionai.training.grad_guard import NaNGuardImpl
from evolutionai.training.loop import TrainLoopImpl
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.schedule.wsd import Wsd

from . import corpus as C
from .padding import IGNORE


@dataclass(frozen=True)
class Size:
    dim: int
    n_heads: int
    head_dim: int
    n_layers: int


# `preregistration_c.md` section 8, verbatim.
SIZES: dict[str, Size] = {
    "size_a": Size(dim=128, n_heads=4, head_dim=32, n_layers=2),
    "size_b": Size(dim=256, n_heads=4, head_dim=64, n_layers=4),
    "size_c": Size(dim=384, n_heads=6, head_dim=64, n_layers=6),
}

SEEDS = (0, 1, 2)
CALIBRATION_SIZE = "size_b"
CALIBRATION_SEED = 0
LEARNING_RATES = (3e-4, 1e-3)

MAX_SEQ_LEN = 64
# The batch is only as wide as the longest scene: `<bos>` + 4*F + `? r o => -> a`
# at F = 8 is 38 tokens, so `x` is 37 wide. Causal attention plus right padding
# plus `ignore_index` makes every trailing pad position inert, so this is the
# same arithmetic on fewer columns, not a different one. The model's
# `max_seq_len` stays 64 -- RoPE has no table, so the parameter count is
# untouched and the frozen section 8 shape still reads as written. (C derives
# `1 + 4*8 + 4 = 37`, which is one short: the answer token is the 38th.)
STREAM_WIDTH = 4 * max(f for f, _ in C.GeneratorConfig().cells) + 6
BATCH_SIZE = 64
TOTAL_STEPS = 20_000
WARMUP_STEPS = 500
PLATEAU_END = 16_000
WEIGHT_DECAY = 0.0
FFN_MULT = 4


def model_config(size: str, vocab_size: int = C.VOCAB_SIZE) -> ModelConfig:
    shape = SIZES[size]
    return ModelConfig(
        dim=shape.dim,
        n_heads=shape.n_heads,
        head_dim=shape.head_dim,
        n_layers=shape.n_layers,
        vocab_size=vocab_size,
        max_seq_len=MAX_SEQ_LEN,
    )


def _kuark(config: ModelConfig) -> KuarkConfig:
    return KuarkConfig(
        n_layers=config.n_layers,
        dim=config.dim,
        n_heads=config.n_heads,
        head_dim=config.head_dim,
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        ffn_mult=FFN_MULT,
    )


def build_net(size: str, seed: int, device: str, vocab_size: int = C.VOCAB_SIZE):
    """Determinism first, then construction: the seed must reach the init."""
    set_best_effort_determinism(seed)
    net = ModelBuilder().build(_kuark(model_config(size, vocab_size)))
    return net.to(device)


def parameter_count(net) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def build_loop(
    *,
    net,
    corpus,
    learning_rate: float,
    device: str,
    total_steps: int = TOTAL_STEPS,
    val_corpus=None,
    eval_every: int = 0,
    evaluator_seed: int | None = None,
    checkpoint_store=None,
    precision_ctx=None,
) -> TrainLoopImpl:
    """The loop, with every argument `TrainLoopImpl` requires and no others.

    `evaluator` and `val_corpus` are passed only by the optimizer calibration
    of D section 5; the nine grid cells run with no in-flight evaluation, which
    is what "on the held-out calibration stream during section 5 only" means.
    """
    optimizer = AdamWFactory().build(net, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    schedule = Wsd(
        max_lr=learning_rate,
        warmup=WARMUP_STEPS,
        plateau_end=PLATEAU_END,
        total_steps=total_steps,
    )
    return TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(reduction="mean", ignore_index=IGNORE),
        grad_guard=NaNGuardImpl(),
        checkpoint_store=checkpoint_store,
        device=device,
        eval_every=eval_every,
        evaluator=None if evaluator_seed is None else EvalDriver(seed=evaluator_seed),
        val_corpus=val_corpus,
        precision_ctx=precision_ctx,
        accum_steps=1,
    )


def checkpoint_store() -> AtomicCheckpointStore:
    return AtomicCheckpointStore()


def loop_record(loop: TrainLoopImpl, net) -> dict:
    """What was actually constructed, read off the objects rather than restated."""
    return {
        "parameters": parameter_count(net),
        "optimizer": type(loop.optimizer).__name__,
        "schedule": type(loop.schedule).__name__,
        "loss_fn": type(loop.loss_fn).__name__,
        "grad_guard": type(loop.grad_guard).__name__,
        "max_norm": float(loop.max_norm),
        "accum_steps": int(loop.accum_steps),
        "precision_ctx": repr(loop.precision_ctx),
        "device": loop.device,
        "ffn_mult": FFN_MULT,
        "weight_decay": WEIGHT_DECAY,
    }
