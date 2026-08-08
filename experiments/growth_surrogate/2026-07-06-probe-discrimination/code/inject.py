"""M3 -- lego injector + commit-path parity (offline, CPU, no training step).

Uses the REAL ``GrowthControllerImpl`` docking methods (``_append_lego``,
``_identity_check``, ``_freeze_base_params``, ``_island_params``) so the probe
path cannot drift from the live commit path. Only the docking + a forward are
exercised here (no ``run_segment``) -- CPU-safe, never touches the GPU / live
loop. The controller's training deps (train_loop/optimizer/state_store/
integration) are stored-but-unused by these methods, so a minimal real
controller suffices; the detector is the only required arg (trivial variant).

Failure-type split (matches the protocol): M3 covers the CONSTRUCT-time and
IDENTITY-time controls (``construct_fail``, ``non_fp_init``). The ``dead_island``
and ``divergent`` pathologies are TRAIN-time and only manifest under a real
probe -> they are M4/Phase-1 territory; M3 just carries their tags.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.core.types.records_growth import GrowthRunConfig
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector


def _token_batch_fn(vocab_size: int, seq_len: int, rows: int = 4):
    def fn(seed: int) -> torch.Tensor:
        torch.manual_seed(int(seed))
        return torch.randint(0, int(vocab_size), (rows, int(seq_len)))
    return fn


def make_controller(
    base_net, spec: BaseRunSpec = BASE_RUN_SPEC, *, seed: int = 0,
    dock_cross_kind: str = "none",
) -> GrowthControllerImpl:
    """A minimal REAL controller whose docking methods act on ``base_net``."""
    cfg = GrowthRunConfig(seed=int(seed), dock_cross_kind=str(dock_cross_kind))
    return GrowthControllerImpl(
        net=base_net,
        train_loop=None, optimizer_factory=None, state_store=None,
        integration=None,  # stored-but-unused by the docking methods
        token_batch_fn=_token_batch_fn(int(spec.vocab_size), int(spec.seq_len)),
        detector=StepBudgetSaturationDetector(every_n_steps=1),
        config=cfg,
    )


def apply_pathology(candidate, base_net) -> None:
    """Apply a control's construct-time pathology to the freshly-docked island.
    non_fp_init/divergent are weight perturbations; dead_island stalls the gate
    so no gradient reaches the block (train-time -> dead_gradient in M4)."""
    p = getattr(candidate, "pathology", None)
    if p is None:
        return
    island_block = base_net.blocks[-1]
    with torch.no_grad():
        if p == "non_fp_init":
            for prm in island_block.new.trainable_island:
                prm.add_(torch.randn_like(prm) * 0.5)
        elif p == "divergent":
            for prm in island_block.new.trainable_island:
                prm.mul_(50.0).add_(torch.randn_like(prm) * 5.0)
        elif p == "dead_island":
            # Disconnect the island from the loss: gate stuck at 0 AND the whole
            # island frozen, so no gradient reaches any island param (grad=None)
            # -> per_block_grad_rms reports no island grad -> dead_gradient.
            gate = getattr(island_block, "mask", None)
            if isinstance(gate, torch.nn.Parameter):
                gate.zero_()
                gate.requires_grad_(False)
            for prm in island_block.new.trainable_island:
                prm.requires_grad_(False)


def strict_island_params(base_net) -> list:
    """ISLAND-ONLY trainable set: the NEWEST block's ``trainable_island``
    + its wrapper's learnable LayerScale gate + the newest cross's params.

    This pins the data factory's scientific contract: a probe row's utility
    label must be causally attributable to the CANDIDATE alone, so ONLY the
    island may train. The engine's A1 trainable-window policy (last-N blocks
    + embed/final_norm/lm_head always trainable) is a PRODUCT-run policy;
    routing it into the probe trains the model's head/norm alongside the
    candidate and contaminates every row (observed live: gen-7 rows all
    quarantined with ``loss_spike`` ~0.0117 while the gate stayed closed).
    """
    block = base_net.blocks[-1]
    params = list(block.new.trainable_island) if hasattr(block, "new") else []
    gate = getattr(block, "mask", None)
    if isinstance(gate, torch.nn.Parameter):
        params.append(gate)
    crosses = getattr(base_net, "cross_connections", None)
    if crosses:
        params.extend(list(crosses[-1].parameters()))
    return params


def dock_freeze_island(candidate, base_net, spec: BaseRunSpec = BASE_RUN_SPEC):
    """Dock a candidate, apply any pathology, freeze EVERYTHING except the
    strict island, and return the island params (+ the controller). Mutates
    ``base_net`` in place; raises on a construct_fail candidate. Docking goes
    through the REAL commit path (``_append_lego``); the freeze is then
    RE-TIGHTENED to island-only via ``strict_island_params`` because the
    engine's ``_freeze_base_params`` follows the A1 product window (last-N +
    embed/final_norm/lm_head trainable), which must not leak into probe rows.
    """
    ctrl = make_controller(base_net, spec, seed=int(spec.torch_seed))
    ctrl._append_lego(candidate.spec)              # noqa: SLF001 -- may raise
    apply_pathology(candidate, base_net)
    ctrl._freeze_base_params(base_net)             # noqa: SLF001
    island = strict_island_params(base_net)
    island_ids = {id(p) for p in island}
    for p in base_net.parameters():
        if id(p) not in island_ids and p.requires_grad:
            p.requires_grad_(False)
            p.grad = None
    return island, ctrl


def dock_freeze_window(candidate, base_net, spec: BaseRunSpec = BASE_RUN_SPEC, *, k: int = 1):
    """Axis-B (freeze policy): keep the last K blocks trainable (rolling window).

    K=1 is EXACTLY ``dock_freeze_island`` (today's ``freeze_below_all``). K>=2
    additionally UN-freezes the K-1 seam blocks below the newest island block --
    their block params AND their companion cross_connections -- so the newest
    block and its neighbour(s) co-adapt. Everything below ``len-K`` (and embed /
    final_norm / transitions) stays frozen. Returns ``(window_params, ctrl)``.

    Per the campaign plan, a RE-THAWED seam block should CONTINUE its optimizer
    state (not reset); that is the caller's optimizer-build concern -- this hook
    only sets the trainable SCOPE and returns the window params.
    """
    island, ctrl = dock_freeze_island(candidate, base_net, spec)   # K=1 baseline
    if int(k) <= 1:
        return island, ctrl
    n = len(base_net.blocks)
    extra: list = []
    seen = {id(p) for p in island}
    # the K-1 seam blocks BELOW the newest (index n-1); newest already in island
    for i in range(max(0, n - int(k)), n - 1):
        for p in base_net.blocks[i].parameters():
            p.requires_grad_(True)
            if id(p) not in seen:
                seen.add(id(p))
                extra.append(p)
    crosses = getattr(base_net, "cross_connections", None)
    if crosses:
        m = len(crosses)
        for i in range(max(0, m - int(k)), m - 1):
            for p in crosses[i].parameters():
                p.requires_grad_(True)
                if id(p) not in seen:
                    seen.add(id(p))
                    extra.append(p)
    return island + extra, ctrl


@dataclass(frozen=True)
class DockResult:
    identity_pass: bool | None
    gate_delta: float | None       # base-vs-grown output delta at the real 1e-4 gate
    commit_parity: bool | None     # base frozen AND island params trainable
    topology_ok: bool | None       # docked block is MaskedBlock(IdentityBlock, Lego)
    n_island: int | None
    construct_error: str | None


def _gate_delta(net, spec: BaseRunSpec, seed: int) -> float:
    """Relative output delta between the real learnable gate (~1e-4) and the
    mask=0 identity, on one seeded batch -- the actual commit-time perturbation
    the mask=0 identity check does NOT cover."""
    wrapped = net.blocks[-1]
    tokens = _token_batch_fn(int(spec.vocab_size), int(spec.seq_len))(int(seed))
    dev = next(net.embed.parameters()).device
    tokens = tokens.to(dev)
    with torch.no_grad():
        y1 = net(tokens).float()                 # real learnable gate
        orig = wrapped._mask_val                 # noqa: SLF001
        wrapped.set_mask(0.0)
        y0 = net(tokens).float()                 # forced identity (= base)
        wrapped.set_mask(orig)
    return float((y1 - y0).norm() / (y0.norm() + 1e-8))


def dock_and_check(candidate, base_net, spec: BaseRunSpec = BASE_RUN_SPEC) -> DockResult:
    """Dock one candidate onto ``base_net`` (mutated in place) and report the
    identity / gate-delta / commit-parity signals. Caller passes a FRESH base
    per candidate to guarantee independence."""
    seed = int(spec.torch_seed)
    ctrl = make_controller(base_net, spec, seed=seed)
    try:
        ctrl._append_lego(candidate.spec)          # noqa: SLF001
    except Exception as exc:  # construct_fail control lands here
        return DockResult(None, None, None, None, None, f"{type(exc).__name__}: {exc}")

    # Topology lock: because we call the REAL _append_lego (no copied logic),
    # the docked block IS whatever the live controller produces. Assert its shape
    # so a future engine change that breaks the contract fails loudly here.
    docked = base_net.blocks[-1]
    topology_ok = (
        type(docked).__name__ == "MaskedBlock"
        and type(getattr(docked, "base", None)).__name__ == "IdentityBlock"
        and type(getattr(docked, "new", None)).__name__ == "LegoBlockImpl"
    )

    # non_fp_init control: perturb the island so the block is NOT identity-safe.
    if candidate.pathology == "non_fp_init":
        with torch.no_grad():
            for p in base_net.blocks[-1].new.trainable_island:
                p.add_(torch.randn_like(p) * 0.5)

    handle = ctrl._build_handle()                  # noqa: SLF001
    identity_pass = bool(ctrl._identity_check(handle))   # noqa: SLF001
    gate_delta = _gate_delta(base_net, spec, seed)

    # commit-path parity: freeze base, island params stay trainable.
    ctrl._freeze_base_params(base_net)             # noqa: SLF001
    island = ctrl._island_params()                 # noqa: SLF001
    island_ids = {id(p) for p in island}
    base_frozen = all(
        (not p.requires_grad) for p in base_net.parameters() if id(p) not in island_ids
    )
    island_trainable = len(island) > 0 and all(p.requires_grad for p in island)
    return DockResult(
        identity_pass, gate_delta, bool(base_frozen and island_trainable),
        bool(topology_ok), len(island), None,
    )
