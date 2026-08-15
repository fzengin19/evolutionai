"""Constrained-random Lego candidate generator (campaign plan section 9).

DO NOT narrow the evolution space: candidates are drawn from the FULL valid axis
pools (all 7 attention, all 4 ffn, all 4 norm, position by compatibility). The
constraints are NOT on type diversity -- they are on the PARAMETER BUDGET (a hard,
post-build measured filter), shape compatibility (d_model fixed to base.dim this
run), function-preserving dock (the zero-init hyper gate), and safety (identity /
gradient / spike), enforced downstream by the probe / dock path.

Everything here is architecture-only and CPU: it never loads the trained
checkpoint. The trainable island param count is measured EXACTLY by constructing
the ``LegoBlockImpl`` directly (= the docked island minus the base) plus 1 for the
MaskedBlock LayerScale gate scalar -- verified identical to a full dock, ~20x
faster, so ``max_attempts`` sweeps stay cheap.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
from evolutionai.model.lego.block import LegoBlockImpl

GENERATOR_VERSION = "3"  # 3: +mamba3 SISO axis (2026-07-21, arXiv 2603.15569; mamba3_mimo registered but POOL-EXCLUDED pending step-time gate; kda registered 2026-07-28 but POOL-EXCLUDED pending an isolated A/B vs gdn)

# FULL valid axis pools (mirror the model registry / legos.VALID_AXES).
ATTENTION_CHOICES = ("softmax", "sparse", "differential", "sigmoid", "relu2",
                     "mamba", "mamba2", "gdn", "mamba3")
FFN_CHOICES = ("swiglu", "geglu", "vanilla", "relu2_ffn")
FFN_HIDDEN_MULT_CHOICES = (2.0, 2.5, 3.0, 3.5, 4.0)
NORM_CHOICES = ("pre_rms", "post_rms", "sandwich", "deep")
MAMBA_ATTN = frozenset({"mamba", "mamba2", "gdn", "mamba3"})
# mamba/mamba2/gdn are recurrence-based (SSD / delta-rule) and take no rotary
# position -> "nope"; every other attention picks a real position axis. All of
# these were verified to dock function-preserving.
NON_MAMBA_POSITIONS = ("rope", "latent", "kerple")
# Old-layer hyper-port buckets over the appended-top base (port < dock_idx).
HYPER_BUCKETS = (("shallow", range(0, 5)), ("mid", range(5, 11)), ("deep", range(11, 16)))


@dataclass(frozen=True)
class GeneratorConfig:
    target_candidates: int = 200
    max_attempts: int = 2000
    seed: int = 0
    depth_min: int = 1
    depth_max: int = 4
    # Residual-stream width is FIXED to base.dim this run. Variable d_model needs
    # an up/down projection adapter -- the fields exist so it can be opened later.
    d_model_min: int = 448
    d_model_max: int = 448
    ffn_hidden_mult_min: float = 2.0
    ffn_hidden_mult_max: float = 4.0
    hyper_port_count_min: int = 1
    hyper_port_count_max: int = 2
    min_total_trainable_params: int = 2_000_000
    max_total_trainable_params: int = 18_000_000
    n_base_blocks: int = 16   # dock_idx == len(base.blocks); ports in 0..n-1


def config_for_scale(*, dim: int, depth_range: tuple[int, int],
                     hyper_port_range: tuple[int, int], n_base_blocks: int,
                     lego_param_min: int, lego_param_max: int,
                     target_candidates: int = 200, max_attempts: int = 2000,
                     seed: int = 0) -> GeneratorConfig:
    """Build a GeneratorConfig from a resolved scale's arch + budget (the pilot path).

    Residual width (`d_model`) is PINNED to the base's `dim`, the param budget to the
    planner's EFFECTIVE band (floor already raised to the smallest buildable island at
    this width), depth / hyper-port ranges to the profile's, and `n_base_blocks` to the
    base depth so hyper-ports index real base layers. Kept in `random_legos` (not the
    scale module) so this file stays decoupled from `scale_profile`: the caller passes
    plain numbers. For the reference scale (dim448, band 2M..18M, depth 1-4, 16 blocks)
    this reproduces the historical default GeneratorConfig field-for-field, so the
    seed-0 candidate set is unchanged."""
    return GeneratorConfig(
        target_candidates=int(target_candidates), max_attempts=int(max_attempts),
        seed=int(seed), depth_min=int(depth_range[0]), depth_max=int(depth_range[1]),
        d_model_min=int(dim), d_model_max=int(dim),
        hyper_port_count_min=int(hyper_port_range[0]),
        hyper_port_count_max=int(hyper_port_range[1]),
        min_total_trainable_params=int(lego_param_min),
        max_total_trainable_params=int(lego_param_max),
        n_base_blocks=int(n_base_blocks))


@dataclass(frozen=True)
class GeneratedCandidate:
    candidate_id: str
    architecture_hash: str
    spec: LegoSpec
    metadata: dict


def _position_for(attn: str, rng: random.Random) -> str:
    if attn in MAMBA_ATTN:
        return "nope"
    return rng.choice(NON_MAMBA_POSITIONS)


def _mult_pool(cfg: GeneratorConfig) -> tuple[float, ...]:
    pool = tuple(m for m in FFN_HIDDEN_MULT_CHOICES
                 if cfg.ffn_hidden_mult_min <= m <= cfg.ffn_hidden_mult_max)
    return pool or (4.0,)


def _gen_layer(rng: random.Random, cfg: GeneratorConfig) -> dict:
    attn = rng.choice(ATTENTION_CHOICES)
    return {
        "position": _position_for(attn, rng),
        "attention": attn,
        "ffn": rng.choice(FFN_CHOICES),
        "norm": rng.choice(NORM_CHOICES),
        "cross": "none",   # layer-cross stays none; old-layer coupling is hyper_ports
        "ffn_hidden_mult": rng.choice(_mult_pool(cfg)),
    }


def _pick_hyper_ports(rng: random.Random, count: int, n_base: int) -> tuple[int, ...]:
    """Stratified: for 1 port pick a bucket then a port; for 2 ports pick two
    DISTINCT buckets when possible, one port each; always unique, sorted, < n_base."""
    buckets = [(name, [i for i in rng_range if i < n_base])
               for name, rng_range in HYPER_BUCKETS]
    buckets = [(n, ports) for n, ports in buckets if ports]
    if not buckets:
        return ()
    if count <= 1:
        _name, ports = rng.choice(buckets)
        return (rng.choice(ports),)
    if len(buckets) >= 2:
        b1, b2 = rng.sample(buckets, 2)
        return tuple(sorted({rng.choice(b1[1]), rng.choice(b2[1])}))
    # only one non-empty bucket but two ports asked: take two distinct from it
    ports = buckets[0][1]
    if len(ports) >= 2:
        return tuple(sorted(rng.sample(ports, 2)))
    return (ports[0],)


def _arch_hash(layers: tuple[dict, ...], hyper_ports: tuple[int, ...]) -> str:
    payload = json.dumps({"layers": [dict(sorted(x.items())) for x in layers],
                          "hyper_ports": list(hyper_ports)},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def island_param_count(spec: LegoSpec, base_spec: BaseRunSpec = BASE_RUN_SPEC) -> int:
    """EXACT trainable island param count = LegoBlockImpl params + 1 (the
    MaskedBlock LayerScale gate scalar the dock adds). Verified == full dock."""
    block = LegoBlockImpl(spec, dim=int(base_spec.dim), n_heads=int(base_spec.n_heads),
                          head_dim=int(base_spec.head_dim))
    return int(sum(p.numel() for p in block.parameters())) + 1


def _metadata(cfg, layers, hyper_ports, arch_hash, npar) -> dict:
    return {
        "generator_version": GENERATOR_VERSION,
        "generator_seed": int(cfg.seed),
        "architecture_hash": arch_hash,
        "depth": len(layers),
        "d_model": int(cfg.d_model_min),
        "attention_sequence": [x["attention"] for x in layers],
        "position_sequence": [x["position"] for x in layers],
        "ffn_kind_sequence": [x["ffn"] for x in layers],
        "ffn_hidden_mult_sequence": [x["ffn_hidden_mult"] for x in layers],
        "norm_sequence": [x["norm"] for x in layers],
        "hyper_ports": list(hyper_ports),
        "trainable_param_count": int(npar),
    }


def generate(cfg: GeneratorConfig = GeneratorConfig(), *,
             base_spec: BaseRunSpec = BASE_RUN_SPEC, count_fn=None) -> dict:
    """Deterministic constrained-random sweep. Returns accepted GeneratedCandidates
    (unique architecture, param budget PASSED) + a reject log (budget failures are
    logged, NEVER counted as dataset samples) + a per-candidate construction skip
    log (one candidate's failure -- e.g. a missing optional dep -- is isolated
    and NEVER aborts the batch; structural fix for the silent-rotation bug). Same
    seed -> same result for accepted/rejects/rejected_construction (the new log
    is purely a function of which attempts raised)."""
    count = count_fn or island_param_count
    rng = random.Random(int(cfg.seed))
    seen: set[str] = set()
    accepted: list[GeneratedCandidate] = []
    rejects: list[dict] = []
    rejected_construction: list[dict] = []
    attempts = 0
    while len(accepted) < cfg.target_candidates and attempts < cfg.max_attempts:
        attempts += 1
        depth = rng.randint(cfg.depth_min, cfg.depth_max)
        layers = tuple(_gen_layer(rng, cfg) for _ in range(depth))
        hc = rng.randint(cfg.hyper_port_count_min, cfg.hyper_port_count_max)
        ports = _pick_hyper_ports(rng, hc, cfg.n_base_blocks)
        arch_hash = _arch_hash(layers, ports)
        if arch_hash in seen:
            continue
        seen.add(arch_hash)
        cid = f"rl_s{cfg.seed}_{arch_hash}"
        spec = LegoSpec(name=cid, layers=layers, hyper_ports=ports, gate_type=GATE_PLASTIC)
        # SS1a (2026-08-14 full-feature campaign): per-candidate isolation.
        # Any single candidate's construction failure (missing optional dep like
        # ``flash-linear-attention``, an incompatible config, an OOM in
        # ``LegoBlockImpl``) MUST NOT abort the whole batch -- wrap each
        # attempt in its own try/except, skip + log + continue. ``max_attempts``
        # still bounds the loop; no new knob.
        try:
            npar = int(count(spec, base_spec))
        except Exception as exc:
            meta = _metadata(cfg, layers, ports, arch_hash, 0)
            rejected_construction.append(
                # `[F3 2026-08-15]` Match the SPEC's SS1a field names exactly:
                # ``reject_reason="construction_error"`` + ``error=...``
                # (NOT the implementation's prior ``"construction_fail"`` /
                # ``"reason"`` -- revision 2 of the SPEC fixed this; consistency
                # between code + SPEC + downstream consumers matters more than
                # which side wins, so the SPEC is the source of truth).
                {"candidate_id": cid, "reject_reason": "construction_error",
                 "error": f"{type(exc).__name__}: {exc}", **meta}
            )
            continue
        meta = _metadata(cfg, layers, ports, arch_hash, npar)
        if not (cfg.min_total_trainable_params <= npar <= cfg.max_total_trainable_params):
            rejects.append({"candidate_id": cid, "reject_reason": "param_budget", **meta})
            continue
        accepted.append(GeneratedCandidate(cid, arch_hash, spec, meta))
    return {
        "accepted": accepted,
        "rejects": rejects,
        "rejected_construction": rejected_construction,
        "attempts": attempts,
        "generator_version": GENERATOR_VERSION,
        "config": asdict(cfg),
    }
