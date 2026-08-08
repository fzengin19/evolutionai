"""Run configuration, model construction, training loop and evaluation.

The engine is NOT touched: the network is built through
``evolutionai.model.builder.ModelBuilder`` with an injected registry
(``DualAxisRegistry``) that adds one extra attention kind. The step loop
here is the experiment's own -- this pilot trains a fixed from-scratch
model and never drives the growth controller, so there is no engine loop
to reuse.

Fairness contract between arms (pre-registered in protocol.md):
  * identical architecture, identical parameter shapes (vocab 26113 in
    BOTH arms; the control simply never uses the [MASK] row),
  * identical window sequence per seed (CRN),
  * identical step count and token count,
  * NO extra forward pass -- objective routing splits the micro-batches
    of one step, mirroring the paper's per-device split,
  * per-step loss weights are NORMALISED, so an arm that contributes
    fewer micro-batches keeps the same gradient scale (and therefore the
    same effective learning rate) as the control.

NOTE on the doubled autoregressive weight: arXiv v1 doubled ``L_AR``
because ``E_t[1/t] = 2``. v2 Appendix B RETRACTS that factor; the shipped
objective is ``alpha * L_AR + (1 - alpha) * L_MD`` with no AR multiplier.
Per-micro-batch routing at rate ``alpha`` realises exactly that mixture in
expectation, so ``ar_loss_weight`` stays 1.0 and is kept in the config
only as an explicit, logged record of the choice.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dual_axis import DUAL_ATTENTION_KIND, DualAxisRegistry, set_attention_mode
from masked_diffusion import corrupt_for_diffusion, masked_diffusion_loss
from repeated_corpus import TokenSlice, epoch_window_plan

from evolutionai.core.types.kuark import AxisKind, KuarkConfig
from evolutionai.model.builder import ModelBuilder

__all__ = [
    "ArmSpec",
    "RunConfig",
    "build_dual_mode_model",
    "evaluate_ar",
    "evaluate_diffusion",
    "route_objectives",
    "train_arm",
]

# vocab 26112 is fully used by the tokenizer, so [MASK] takes a NEW row.
BASE_VOCAB = 26112
MASK_ID = 26112
VOCAB = 26113


@dataclass(frozen=True)
class RunConfig:
    """Frozen run spec -- every arm gets the same one except ``alpha_ar``."""

    seq_len: int = 256
    dim: int = 256
    layers: int = 6
    heads: int = 4
    head_dim: int = 64
    ffn_mult: int = 4
    micro_batch: int = 8
    accum: int = 8
    steps: int = 3000
    lr: float = 6e-4
    warmup: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 150
    eval_windows: int = 192
    # t_min truncates the 1/t weight. At seq_len 256 the expected masked
    # count is t * 255, so 0.01 keeps it above 2 -- zero-mask rows (which
    # correctly contribute 0) stay rare without forcing a biased mask.
    t_min: float = 0.01
    ar_loss_weight: float = 1.0  # v2 Appendix B retracts v1's 2x factor
    train_data: str = "data/data.bin"
    heldout_data: str = "data/dev.bin"
    train_offset_tokens: int = 0
    heldout_offset_tokens: int = 0
    heldout_tokens: int = 4_000_000

    @property
    def seqs_per_step(self) -> int:
        return self.micro_batch * self.accum

    @property
    def tokens_per_step(self) -> int:
        return self.seqs_per_step * self.seq_len


@dataclass(frozen=True)
class ArmSpec:
    """One A/B arm. Everything except these fields is shared across arms.

    Attributes:
        name: arm label used in results.
        alpha_ar: fraction of each step's micro-batches routed to the
            autoregressive objective (1.0 = pure AR control).
        skip_non_ar: when True the non-AR micro-batches are DROPPED instead
            of running the diffusion objective. This is the council's
            optimization control (``ar_thin``): identical optimizer steps,
            identical LR schedule, identical data order, but the AR
            objective sees only ``alpha_ar`` of the tokens -- exactly the
            AR exposure the dual arm has. It separates "the diffusion
            objective helps" from "seeing each token fewer times helps".
        input_noise: probability of replacing an input token with a uniform
            random token, causal AR loss on all positions
            (``ar_noise``). The council's cheap-regulariser control: it is
            input corruption WITHOUT bidirectional context or the diffusion
            weighting, so a dual win that this arm reproduces is generic
            regularisation rather than dual-objective training.
    """

    name: str
    alpha_ar: float
    skip_non_ar: bool = False
    input_noise: float = 0.0


def build_dual_mode_model(cfg: RunConfig, *, seed: int) -> torch.nn.Module:
    """Build the fixed model with the switchable attention axis injected."""
    torch.manual_seed(seed)
    kuark = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=cfg.layers,
        dim=cfg.dim,
        n_heads=cfg.heads,
        head_dim=cfg.head_dim,
        ffn_mult=cfg.ffn_mult,
        vocab_size=VOCAB,
        max_seq_len=cfg.seq_len,
    )
    specs = tuple(
        {
            "position": "rope",
            "attention": DUAL_ATTENTION_KIND,
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(cfg.layers)
    )
    builder = ModelBuilder(DualAxisRegistry())
    net = builder.build(kuark, block_specs=specs)
    set_attention_mode(net, bidirectional=False)  # loud if the registry was ignored
    return net


def route_objectives(
    accum: int, alpha_ar: float, generator: torch.Generator
) -> list[bool]:
    """Return per-micro-batch objective flags (True = autoregressive).

    Stratified rather than i.i.d. Bernoulli: the integer part of
    ``accum * alpha`` is deterministic and only the fractional remainder is
    random, so the realised mix tracks the target ratio tightly (at
    ``accum = 8``, alpha = 1/8 gives exactly 1 AR micro-batch every step; an
    i.i.d. Bernoulli draw would leave ~34% of steps with no AR update at
    all, injecting objective-mix noise the arms should not differ by).
    """
    exact = accum * float(alpha_ar)
    base = int(math.floor(exact))
    remainder = exact - base
    extra = int(torch.rand(1, generator=generator, device="cpu").item() < remainder)
    n_ar = min(accum, base + extra)
    flags = [True] * n_ar + [False] * (accum - n_ar)
    order = torch.randperm(accum, generator=generator, device="cpu").tolist()
    return [flags[i] for i in order]


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def _corrupt_inputs(
    inputs: torch.Tensor, probability: float, generator: torch.Generator
) -> torch.Tensor:
    """Replace input tokens with uniform random ones (the regulariser control).

    Deliberately NOT [MASK]: this arm must be corruption WITHOUT any
    diffusion machinery, so it draws from the real token range only.
    """
    draw = torch.rand(inputs.shape, generator=generator, device=inputs.device)
    noise = torch.randint(
        0, BASE_VOCAB, inputs.shape, generator=generator, device=inputs.device
    )
    return torch.where(draw < probability, noise, inputs)


@torch.no_grad()
def evaluate_ar(
    net: torch.nn.Module,
    corpus: TokenSlice,
    starts: np.ndarray,
    device: torch.device,
    *,
    micro_batch: int,
) -> tuple[float, np.ndarray]:
    """Causal, unmasked AR cross-entropy -- the PRIMARY metric.

    Measured identically for every arm. Returns ``(mean_ce, per_window_ce)``;
    the per-window array feeds the within-seed paired bootstrap.
    """
    was_training = net.training
    net.eval()
    set_attention_mode(net, bidirectional=False)
    per_window: list[np.ndarray] = []
    for offset in range(0, len(starts), micro_batch):
        x, y = corpus.batch(starts[offset : offset + micro_batch], device)
        with _autocast(device):
            logits = net(x)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            y.reshape(-1),
            reduction="none",
        ).view_as(y)
        per_window.append(ce.mean(dim=1).cpu().numpy())
    if was_training:
        net.train()
    values = np.concatenate(per_window)
    return float(values.mean()), values


@torch.no_grad()
def evaluate_diffusion(
    net: torch.nn.Module,
    corpus: TokenSlice,
    starts: np.ndarray,
    device: torch.device,
    *,
    micro_batch: int,
    t_min: float,
    seed: int,
) -> float:
    """Bidirectional masked-diffusion loss on held-out windows (SECONDARY).

    The corruption generator is seeded per call, so every arm is scored on
    byte-identical masks.
    """
    was_training = net.training
    net.eval()
    set_attention_mode(net, bidirectional=True)
    generator = torch.Generator(device=device).manual_seed(seed)
    totals: list[float] = []
    for offset in range(0, len(starts), micro_batch):
        x, y = corpus.batch(starts[offset : offset + micro_batch], device)
        batch = corrupt_for_diffusion(
            x, mask_id=MASK_ID, generator=generator, t_min=t_min
        )
        with _autocast(device):
            logits = net(batch.inputs)
        totals.append(float(masked_diffusion_loss(logits, y, batch).item()))
    set_attention_mode(net, bidirectional=False)
    if was_training:
        net.train()
    return float(np.mean(totals))


def _lr_at(cfg: RunConfig, step: int) -> float:
    if step < cfg.warmup:
        return cfg.lr * float(step + 1) / max(1, cfg.warmup)
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    floor = 0.1 * cfg.lr
    return floor + 0.5 * (cfg.lr - floor) * (1.0 + math.cos(math.pi * progress))


def train_arm(
    *,
    cfg: RunConfig,
    spec: ArmSpec,
    seed: int,
    train_corpus: TokenSlice,
    heldout_corpus: TokenSlice,
    heldout_starts: np.ndarray,
    train_probe_starts: np.ndarray,
    device: torch.device,
) -> dict:
    """Train one arm and return its full record (curves + final metrics)."""
    arm, alpha_ar = spec.name, spec.alpha_ar
    net = build_dual_mode_model(cfg, seed=seed).to(device)
    net.train()
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    total_windows = cfg.steps * cfg.seqs_per_step
    plan = epoch_window_plan(train_corpus.n_windows, total_windows, seed=seed)
    window_starts = train_corpus.window_starts()

    # Data order is CRN-shared; routing draws from its OWN generator so the
    # objective mix cannot perturb which windows an arm sees.
    route_gen = torch.Generator(device="cpu").manual_seed(seed + 777_000)
    mask_gen = torch.Generator(device=device).manual_seed(seed + 555_000)

    curve: list[dict] = []
    ar_losses: list[float] = []
    diffusion_losses: list[float] = []
    realised_ar_micro = 0
    realised_diffusion_micro = 0
    eval_time = 0.0
    started = time.perf_counter()

    def _measure(step: int) -> dict:
        heldout_ce, _ = evaluate_ar(
            net, heldout_corpus, heldout_starts, device, micro_batch=cfg.micro_batch
        )
        probe_ce, _ = evaluate_ar(
            net, train_corpus, train_probe_starts, device, micro_batch=cfg.micro_batch
        )
        return {
            "step": int(step),
            "heldout_ar_ce": heldout_ce,
            "train_probe_ar_ce": probe_ce,
            "memorization_gap": heldout_ce - probe_ce,
        }

    t_eval = time.perf_counter()
    curve.append(_measure(0))
    eval_time += time.perf_counter() - t_eval

    for step in range(1, cfg.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = _lr_at(cfg, step - 1)
        optimizer.zero_grad(set_to_none=True)

        flags = route_objectives(cfg.accum, alpha_ar, route_gen)
        # ``ar_thin`` drops the non-AR micro-batches entirely; the remaining
        # ones are re-normalised so the gradient scale (and thus the
        # effective LR) matches every other arm.
        active = [
            (micro, is_ar)
            for micro, is_ar in enumerate(flags)
            if is_ar or not spec.skip_non_ar
        ]
        weights = [cfg.ar_loss_weight if is_ar else 1.0 for _, is_ar in active]
        weight_sum = float(sum(weights)) if weights else 1.0
        base = (step - 1) * cfg.seqs_per_step
        # Losses are collected as TENSORS and synchronised once per step.
        # A ``.item()`` inside the micro-batch loop would force a GPU->CPU
        # sync before every backward and serialise the whole step.
        step_ar: list[torch.Tensor] = []
        step_diffusion: list[torch.Tensor] = []

        for (micro, is_ar), weight in zip(active, weights):
            lo = base + micro * cfg.micro_batch
            starts = window_starts[plan[lo : lo + cfg.micro_batch]]
            x, y = train_corpus.batch(starts, device)
            if is_ar:
                if spec.input_noise > 0.0:
                    x = _corrupt_inputs(x, spec.input_noise, mask_gen)
                set_attention_mode(net, bidirectional=False)
                with _autocast(device):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1)
                    )
                step_ar.append(loss.detach())
                realised_ar_micro += 1
            else:
                set_attention_mode(net, bidirectional=True)
                batch = corrupt_for_diffusion(
                    x, mask_id=MASK_ID, generator=mask_gen, t_min=cfg.t_min
                )
                with _autocast(device):
                    logits = net(batch.inputs)
                    loss = masked_diffusion_loss(logits, y, batch)
                step_diffusion.append(loss.detach())
                realised_diffusion_micro += 1
            (loss * (weight / weight_sum)).backward()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        optimizer.step()
        if step_ar:
            ar_losses.append(float(torch.stack(step_ar).mean().item()))
        if step_diffusion:
            diffusion_losses.append(float(torch.stack(step_diffusion).mean().item()))

        if step % cfg.eval_every == 0 or step == cfg.steps:
            t_eval = time.perf_counter()
            point = _measure(step)
            eval_time += time.perf_counter() - t_eval
            curve.append(point)
            print(
                f"  [{arm}/seed{seed}] step {step}/{cfg.steps} "
                f"heldout {point['heldout_ar_ce']:.4f} "
                f"probe {point['train_probe_ar_ce']:.4f} "
                f"gap {point['memorization_gap']:+.4f}",
                flush=True,
            )

    wall = (time.perf_counter() - started) - eval_time
    set_attention_mode(net, bidirectional=False)
    heldout_ce, per_window = evaluate_ar(
        net, heldout_corpus, heldout_starts, device, micro_batch=cfg.micro_batch
    )
    probe_ce, _ = evaluate_ar(
        net, train_corpus, train_probe_starts, device, micro_batch=cfg.micro_batch
    )
    diffusion_ce = evaluate_diffusion(
        net,
        heldout_corpus,
        heldout_starts,
        device,
        micro_batch=cfg.micro_batch,
        t_min=cfg.t_min,
        seed=90_001,
    )
    best = min(curve, key=lambda point: point["heldout_ar_ce"])

    return {
        "arm": arm,
        "alpha_ar": float(alpha_ar),
        "skip_non_ar": bool(spec.skip_non_ar),
        "input_noise": float(spec.input_noise),
        "seed": int(seed),
        "config": asdict(cfg),
        "params_total": int(sum(p.numel() for p in net.parameters())),
        "params_unique": int(
            sum({id(p): p.numel() for p in net.parameters()}.values())
        ),
        "train_slice_tokens": int(train_corpus.n_tokens),
        "train_windows": int(train_corpus.n_windows),
        # Repetitions are reported PER OBJECTIVE, not from the plan: an arm
        # that drops or reroutes micro-batches does NOT see the planned 128
        # passes with its autoregressive objective, and 'ar_thin' exists
        # precisely to have a reduced AR exposure. A single plan-derived
        # number would contradict that arm's definition.
        "planned_repetitions": float(
            cfg.steps * cfg.seqs_per_step / max(1, train_corpus.n_windows)
        ),
        "ar_repetitions": float(
            realised_ar_micro * cfg.micro_batch / max(1, train_corpus.n_windows)
        ),
        "diffusion_repetitions": float(
            realised_diffusion_micro * cfg.micro_batch / max(1, train_corpus.n_windows)
        ),
        "ar_tokens_seen": int(realised_ar_micro * cfg.micro_batch * cfg.seq_len),
        "diffusion_tokens_seen": int(
            realised_diffusion_micro * cfg.micro_batch * cfg.seq_len
        ),
        "realised_ar_fraction": float(
            realised_ar_micro / (cfg.steps * cfg.accum)
        ),
        "final_heldout_ar_ce": heldout_ce,
        "final_train_probe_ar_ce": probe_ce,
        "final_memorization_gap": heldout_ce - probe_ce,
        "final_heldout_diffusion_ce": diffusion_ce,
        "best_heldout_ar_ce": float(best["heldout_ar_ce"]),
        "best_heldout_step": int(best["step"]),
        "mean_train_ar_loss": float(np.mean(ar_losses)) if ar_losses else None,
        "mean_train_diffusion_loss": (
            float(np.mean(diffusion_losses)) if diffusion_losses else None
        ),
        "heldout_per_window_ce": [float(v) for v in per_window],
        "curve": curve,
        "wall_sec": float(wall),
        "tokens_per_sec": float(cfg.steps * cfg.tokens_per_step / max(wall, 1e-9)),
        "peak_vram_mb": (
            float(torch.cuda.max_memory_allocated() / 1024**2)
            if device.type == "cuda"
            else 0.0
        ),
    }


def resolve_repo_path(relative: str) -> Path:
    """Resolve a repo-relative data path from this file's location."""
    return Path(__file__).resolve().parents[4] / relative
