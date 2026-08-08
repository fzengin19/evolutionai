"""M4 -- probe runner (CRN base-vs-grown). Mechanism is CPU-safe; the real
fidelity sweep (many candidates x 50-400 steps) runs on GPU in a user-paused
window (M7). Here the probe:

  * docks + freezes via the REAL commit path (inject.dock_freeze_island),
  * builds an ISLAND-ONLY sf_normuon optimizer,
  * drives TrainLoopImpl.run_segment(steps=1) N times with island_start_idx set
    so the frozen base runs under no_grad (split forward = the commit path),
  * after each step reads per_block_grad_rms(island) + optimizer.state_metrics(),
  * scores a FIXED seeded CRN batch through the grown net (real gate) AND the
    frozen base (mask=0 = identity) -- the per-step delta is the reject signal;
  * returns the schema's ``probe`` telemetry block.

The frozen base is a STATIC reference: its CRN loss is computed ONCE (it does
not train). Determinism (TrainLoopImpl seeds np.default_rng(0)) makes two probes
of the same candidate on a freshly-loaded base byte-identical -- the candidate-
independence guarantee (proved in accept_m4 by fresh-load, the strongest form).
The sweep CURRENTLY fresh-loads the base per candidate (the canonical, provably-
independent correctness path). A StateStore (load once, snapshot/restore net +
optimizer state between candidates) is a FUTURE speed optimisation, not yet
implemented -- fresh-load is slower on GPU but never compromises validity.

On GPU (``device="cuda"`` + ``spec.perf_fast``) the CRN scorer and the train step
use the SAME fused lm_head+CE path as production (``net(x, return_hidden=True)``
-> ``CrossEntropyLoss(..., lm_head_weight=...)``), so the full ``(tokens x vocab)``
logits are never materialised (tens of GB at V=26112 x a 128-batch). The island
optimiser is the standard freshly-docked-block build: ``new_params`` non-empty ->
``NEW_BLOCK_WARMUP_STEPS`` (200) eta ramp -- a DELIBERATE policy, distinct from the
base full-run ``spec.warmup_steps`` (2000); the actual value is logged per sample.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject import dock_freeze_island  # noqa: E402
from gate_dose import GateDosePolicy, apply_gate_policy  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.loop import TrainLoopImpl, per_block_grad_rms
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import (
    NEW_BLOCK_WARMUP_STEPS,
    SFNorMuonFactory,
)

DATA_DIR = Path("data")
TRAIN_BIN_NAME = "data.bin"
# CPU dry-run / accept batch: tiny (mechanism only). The GPU sweep uses
# spec.micro_batch (set by the caller) to honour the fill-VRAM mandate.
CPU_PROBE_BATCH = 4


def resolve_perf_fast(device: str, spec: BaseRunSpec) -> bool:
    """Fused lm_head+CE only on GPU (the Liger kernel is CUDA-only); CPU always
    uses the plain logits+CE path. Mirrors production's device gating."""
    return bool(device == "cuda" and getattr(spec, "perf_fast", False))


def _finite_or_none(value) -> float | None:
    """Return a finite float or None -- a NaN/Inf/unreadable value becomes null so
    it never reaches the JSON (task 3: no tensor object, no NaN/Inf in a series)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _read_gate_value(block) -> float | None:
    """The newest MaskedBlock's LEARNABLE gate scalar via its own accessor
    (``gate_raw_value``); null-safe if the block exposes no gate."""
    accessor = getattr(block, "gate_raw_value", None)
    if not callable(accessor):
        return None
    try:
        return _finite_or_none(accessor())
    except Exception:  # noqa: BLE001 -- telemetry read must never break the probe
        return None


def _crn_batch(corpus, seed: int, device: str):
    rng = np.random.default_rng(int(seed))
    x_np, y_np = corpus.random_batch(int(corpus.batch_size), rng)
    x = torch.as_tensor(np.asarray(x_np), dtype=torch.long, device=device)
    y = torch.as_tensor(np.asarray(y_np), dtype=torch.long, device=device)
    return x, y


def _crn_loss(net, x, y, *, mask, perf_fast: bool = False, loss_fn=None) -> float:
    """Score a CRN batch through ``net``. On ``perf_fast`` (GPU) route through the
    SAME fused lm_head+CE as the train step so the full logits are never
    materialised; on CPU take the plain logits + CE path (byte-comparable value).
    """
    wrapped = net.blocks[-1]
    with torch.no_grad():
        orig = None
        if mask is not None:
            orig = wrapped._mask_val            # noqa: SLF001
            wrapped.set_mask(float(mask))
        if perf_fast:
            hidden = net(x, return_hidden=True)
            weight = getattr(getattr(net, "lm_head", None), "weight", None)
            out = (loss_fn or CrossEntropyLoss())(
                hidden.reshape(-1, hidden.size(-1)), y.reshape(-1),
                lm_head_weight=weight,
            )
            loss = float(out.scalar)
        else:
            logits = net(x).float()
            loss = float(
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            )
        if orig is not None:
            wrapped.set_mask(orig)
    return loss


def _crn_hidden(net, x, *, mask):
    """Return the hidden output for one gate counterfactual on a CRN batch."""
    wrapped = net.blocks[-1]
    orig = wrapped._mask_val  # noqa: SLF001
    if mask is not None:
        wrapped.set_mask(float(mask))
    try:
        with torch.no_grad():
            return net(x, return_hidden=True).float()
    finally:
        wrapped.set_mask(orig)


def _relative_norm(delta, reference) -> float:
    denom = float(reference.norm().item()) + 1e-8
    return float(delta.norm().item() / denom)


def _output_contribution(net, x, *, live_mask: float | None) -> dict:
    """Measure base/live/full hidden-output contribution on one CRN batch."""
    base = _crn_hidden(net, x, mask=0.0)
    live = _crn_hidden(net, x, mask=live_mask)
    full = _crn_hidden(net, x, mask=1.0)
    result = {
        "live_vs_base_rel": _relative_norm(live - base, base),
        "full_vs_base_rel": _relative_norm(full - base, base),
        "live_vs_full_rel": _relative_norm(live - full, base),
    }
    del base, live, full
    return result


def probe(
    candidate, base_net, *, n_steps: int, spec: BaseRunSpec = BASE_RUN_SPEC,
    device: str = "cpu", batch_size: int = CPU_PROBE_BATCH, crn_seed: int = 0,
    gate_policy: GateDosePolicy | None = None,
    measure_output_contribution: bool = False,
    checkpoint_path: Path | str | None = None,
    checkpoint_metadata: dict | None = None,
    resume_checkpoint_path: Path | str | None = None,
) -> dict:
    """Dock+freeze+island-train ``candidate`` on ``base_net`` for ``n_steps`` and
    return the ``probe`` telemetry block. Mutates ``base_net`` in place.

    ``perf_fast`` (fused CE) and the island warmup are derived here, not passed --
    the caller only chooses ``device`` + ``batch_size``. Both actual values are
    echoed in ``tel['run_config']`` so every logged sample is honest about how it
    was measured. ``resume_checkpoint_path`` reconstructs the same docked
    candidate and restores the complete optimizer/sampler/RNG state before
    running only the remaining steps up to ``n_steps``.
    """
    perf_fast = resolve_perf_fast(device, spec)
    loss_fn = CrossEntropyLoss()
    island, _ctrl = dock_freeze_island(candidate, base_net, spec)
    applied_gate = apply_gate_policy(base_net, gate_policy) if gate_policy else None

    # Standard freshly-docked-block optimiser: non-empty new_params -> the island
    # gets NEW_BLOCK_WARMUP_STEPS (200) eta ramp (deliberate policy, logged).
    optim = SFNorMuonFactory().build(
        base_net, lr=float(spec.lr),
        new_params={id(p) for p in island}, weight_decay=float(spec.weight_decay),
    )
    island_warmup = NEW_BLOCK_WARMUP_STEPS
    corpus = MemmapCorpus(DATA_DIR / TRAIN_BIN_NAME, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    corpus.batch_size = int(batch_size)

    loop = TrainLoopImpl(
        net=base_net, corpus=corpus, optimizer=optim, schedule=None,
        loss_fn=loss_fn, grad_guard=NaNGuard(), device=device,
        island_start_idx=len(base_net.blocks) - 1, perf_fast=perf_fast,
        checkpoint_blocks=False,
    )

    resume_loaded = None
    resume_from_step = 0
    if resume_checkpoint_path is not None:
        from resumable_probe_checkpoint import load_resumable_checkpoint

        resume_loaded = load_resumable_checkpoint(
            resume_checkpoint_path,
            model=base_net,
            optimizer=optim,
            sampler=corpus,
            loop=loop,
        )
        saved_metadata = resume_loaded.get("metadata", {})
        saved_candidate = saved_metadata.get("candidate_id")
        if saved_candidate is not None and str(saved_candidate) != str(candidate.name):
            raise ValueError(
                f"checkpoint candidate {saved_candidate!r} does not match "
                f"requested candidate {candidate.name!r}"
            )
        saved_batch = saved_metadata.get("probe_batch_size")
        if saved_batch is not None and int(saved_batch) != int(batch_size):
            raise ValueError(
                f"checkpoint batch size {saved_batch} does not match {batch_size}"
            )
        resume_from_step = int(resume_loaded["step"])
        if int(n_steps) < resume_from_step:
            raise ValueError(
                f"target probe step {n_steps} precedes checkpoint step {resume_from_step}"
            )

    crn_x, crn_y = _crn_batch(corpus, crn_seed, device)
    source_summary = (
        resume_loaded.get("metadata", {}).get("source_probe_summary", {})
        if resume_loaded is not None else {}
    )
    if "base_loss" in source_summary:
        base_loss = float(source_summary["base_loss"])
    else:
        base_loss = _crn_loss(
            base_net, crn_x, crn_y, mask=0.0,  # STATIC reference
            perf_fast=perf_fast, loss_fn=loss_fn,
        )

    # EXACT attached_loss: the grown model's CRN loss with the real gate, measured
    # ONCE right after dock -- BEFORE any TrainLoop step runs. This is the true
    # dock-time shock reference (initial_loss_jump = attached - base). The
    # post-step-1 grown loss (first element of crn_grown_loss_series) is NOT this;
    # keeping attached_loss separate is what makes the shock features exact.
    attached_loss = (
        _finite_or_none(source_summary.get("attached_loss"))
        if resume_loaded is not None else
        _crn_loss(base_net, crn_x, crn_y, mask=None,
                  perf_fast=perf_fast, loss_fn=loss_fn)
    )
    continuation_start_loss = (
        _crn_loss(base_net, crn_x, crn_y, mask=None,
                  perf_fast=perf_fast, loss_fn=loss_fn)
        if resume_loaded is not None else None
    )
    output_initial = None
    if measure_output_contribution:
        output_initial = _output_contribution(base_net, crn_x, live_mask=None)

    expected_dead_island = getattr(candidate, "pathology", None) == "dead_island"
    tel: dict = {
        "steps": int(n_steps), "steps_requested": int(n_steps), "steps_completed": 0,
        "probe_status": (
            "expected_dead_island" if expected_dead_island else
            ("continued" if resume_loaded is not None else "completed")
        ),
        "continuation_from_step": (
            int(resume_from_step) if resume_loaded is not None else None
        ),
        "crn_seed": int(crn_seed),
        "base_loss": float(base_loss), "attached_loss": (
            float(attached_loss) if attached_loss is not None else None
        ),
        "attached_loss_source": (
            "exact_pre_step" if resume_loaded is None else "source_probe_checkpoint"
        ),
        "crn_base_loss_series": [], "crn_grown_loss_series": [], "crn_delta_series": [],
        "island_grad_rms_series": [], "xz_rel_dist_series": [],
        # Per-LAYER credit assignment inside the lego (schema v6): one entry per
        # step; each entry is a list of param-normalized grad RMS values, one per
        # inner lego layer (same per_block_grad_rms machinery as the island
        # total). None for a step where the inner layers are not introspectable.
        "island_layer_grad_rms_series": [],
        # Phase B raw scalar series (storage-only, null-safe, never a tensor/NaN):
        # the learnable gate value and the ACTUALLY-USED island LR at each step.
        "gate_value_series": [], "optimizer_lr_series": [],
        # provenance for optimizer_lr_series: read from the island optimizer's
        # own state_metrics().current_lr (reflects the warmup ramp) -- available.
        "optimizer_lr_origin": "measured_state_metrics_current_lr",
    }   # NOTE: gate_delta / identity_pass are M3 signals -- the caller merges
        # them in; probe must NOT set them here or it would clobber the M3 values.
    if continuation_start_loss is not None:
        tel["continuation_start_loss"] = float(continuation_start_loss)
    if gate_policy is not None:
        tel["gate_policy_id"] = gate_policy.policy_id
        tel["gate_override"] = applied_gate
    if measure_output_contribution:
        tel["output_contribution_initial"] = output_initial
    _cuda = device == "cuda" and torch.cuda.is_available()
    if _cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()          # flush pending work before timing
    t0 = time.perf_counter()
    steps_to_run = int(n_steps) - int(resume_from_step)
    if expected_dead_island:
        # The negative control deliberately has no trainable loss path. Do not
        # call TrainLoop in that state: backward would correctly reject it, but
        # swallowing that failure and pretending that N updates ran corrupts a
        # calibration. Its zero-update status is explicit and auditable instead.
        for _ in range(steps_to_run):
            tel["island_grad_rms_series"].append(None)
            tel["island_layer_grad_rms_series"].append(None)
            tel["xz_rel_dist_series"].append(None)
            tel["optimizer_lr_series"].append(None)
            tel["gate_value_series"].append(_read_gate_value(base_net.blocks[-1]))
            tel["crn_base_loss_series"].append(base_loss)
            tel["crn_grown_loss_series"].append(attached_loss)
            tel["crn_delta_series"].append(attached_loss - base_loss)
    else:
        for probe_step in range(steps_to_run):
            segment = loop.run_segment(steps=1)
            if int(segment.steps_used) != 1:
                raise RuntimeError(
                    f"probe step {probe_step} did not complete; refusing partial telemetry"
                )
            tel["steps_completed"] += 1
            rms, _counts = per_block_grad_rms(base_net.blocks)
            tel["island_grad_rms_series"].append(rms[-1] if rms else None)
            # Layer-level credit assignment: the docked island is
            # MaskedBlock(base=Identity, new=LegoBlockImpl(inner=[Block...])).
            # Grads are still live here (before the next zero_grad), so the same
            # param-normalized RMS is read per INNER lego layer.
            lego_layers = getattr(getattr(base_net.blocks[-1], "new", None), "inner", None)
            if lego_layers is not None:
                layer_rms, _lcounts = per_block_grad_rms(lego_layers)
                tel["island_layer_grad_rms_series"].append(layer_rms)
            else:
                tel["island_layer_grad_rms_series"].append(None)
            sm = getattr(optim, "state_metrics", None)
            metrics_now = sm() if callable(sm) else {}
            tel["xz_rel_dist_series"].append(_finite_or_none(metrics_now.get("xz_rel_dist")))
            tel["optimizer_lr_series"].append(_finite_or_none(metrics_now.get("current_lr")))
            tel["gate_value_series"].append(_read_gate_value(base_net.blocks[-1]))
            grown_loss = _crn_loss(base_net, crn_x, crn_y, mask=None,  # real gate
                                   perf_fast=perf_fast, loss_fn=loss_fn)
            tel["crn_base_loss_series"].append(base_loss)
            tel["crn_grown_loss_series"].append(grown_loss)
            tel["crn_delta_series"].append(grown_loss - base_loss)
    if _cuda:
        torch.cuda.synchronize()          # CUDA is async -- wait before stopping the clock
    elapsed = time.perf_counter() - t0

    if measure_output_contribution:
        tel["output_contribution_final"] = _output_contribution(
            base_net, crn_x, live_mask=None,
        )

    # Cost VECTOR (campaign plan section 1): improvement-per-cost needs the full
    # vector. optimizer_state_bytes is MEASURED from the live optimizer state
    # (sf_normuon keeps y/z/x + s + 1-D m/v -- not a fixed 3x guess). peak_vram
    # is GPU-only; flops_per_token / tokens_to_target_improvement are filled
    # downstream (estimator / metrics).
    n_island = int(sum(int(p.numel()) for p in island))
    opt_bytes = 0
    for st in getattr(optim, "state", {}).values():
        for v in st.values():
            if torch.is_tensor(v):
                opt_bytes += int(v.numel()) * int(v.element_size())
    # cost_budget_id keys the measurement regime so a step_time / peak_vram from
    # one setup is NEVER compared against another's: device + batch + seq + fused.
    budget_id = (f"{device}-mb{int(batch_size)}-seq{int(spec.seq_len)}"
                 f"-pf{int(perf_fast)}")
    peak_bytes = int(torch.cuda.max_memory_reserved()) if _cuda else None
    tel["cost"] = {
        "trainable_param_count": n_island,
        "step_time": elapsed / max(int(n_steps), 1),
        # peak_vram is kept for back-compat and its unit is now explicit: GIGABYTES
        # (bytes / 1e9). peak_reserved_memory_bytes is the NEW canonical field, in
        # bytes, so downstream code never has to guess the unit.
        "peak_vram": (peak_bytes / 1e9 if peak_bytes is not None else None),
        "peak_reserved_memory_bytes": peak_bytes,
        "optimizer_state_bytes": int(opt_bytes),
        # provenance for the bytes number: MEASURED from live optimizer.state
        # (not a 3x guess). Downstream comparisons trust "measured" over any
        # estimate, and CPU-vs-GPU rows stay separable via cost_budget_id.
        "optimizer_state_origin": "measured",
        "cost_budget_id": budget_id,
        "flops_per_token": None,
        "tokens_to_target_improvement": None,
    }
    # Honest echo of HOW this probe was measured -- surfaced in every sample so a
    # reader never has to guess batch / fused / warmup from defaults.
    tel["run_config"] = {
        "device": device,
        "batch_size": int(batch_size),
        "seq_len": int(spec.seq_len),
        "perf_fast": bool(perf_fast),
        "island_optimizer_warmup": int(island_warmup),
        "lr": float(spec.lr),
        "probe_status": tel["probe_status"],
    }
    if gate_policy is not None:
        tel["run_config"]["gate_policy_id"] = gate_policy.policy_id
        tel["run_config"]["gate_override"] = applied_gate
    if measure_output_contribution:
        tel["run_config"]["output_contribution_measured"] = True
    if checkpoint_path is not None:
        from resumable_probe_checkpoint import save_resumable_checkpoint

        metadata = dict(checkpoint_metadata or {})
        metadata.update({
            "candidate_id": str(candidate.name),
            "n_steps": int(n_steps),
            "probe_batch_size": int(batch_size),
            "probe_crn_seed": int(crn_seed),
            "probe_run_config": dict(tel["run_config"]),
            "source_probe_summary": {
                "base_loss": float(base_loss),
                "attached_loss": (
                    float(attached_loss) if attached_loss is not None else None
                ),
                "source_steps": (
                    int(resume_from_step)
                    if resume_loaded is not None else int(n_steps)
                ),
            },
        })
        audit = save_resumable_checkpoint(
            checkpoint_path,
            model=base_net,
            optimizer=optim,
            sampler=corpus,
            loop_rng_state=loop.rng_state(),
            step=int(n_steps),
            metadata=metadata,
        )
        tel["checkpoint_path"] = str(checkpoint_path)
        tel["checkpoint_sha256"] = str(audit["integrity_sha256"])
        tel["checkpoint_format_version"] = int(audit["format_version"])
    return tel
