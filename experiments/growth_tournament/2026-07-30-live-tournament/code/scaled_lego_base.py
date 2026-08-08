"""Scale-resolved, Lego-composed base spec for the Kosu A run -- WIRING ONLY.

This module invents NOTHING. Every number it produces comes from a part
the system already ships; its whole job is to connect four of them that
were never connected:

  1. ``scale_profile.resolve_scale(scale)``      -- the numeric scale dial.
     One input, and every architecture / lego-budget / probe-ladder value
     is a RESOLVED OUTPUT that was built and COUNTED by the real builder.
  2. ``scale_planner._base_spec_for(profile)``   -- that profile as a
     ``BaseRunSpec`` whose ``expected_param_count`` is the MEASURED built
     count, so ``train_base.py``'s strict guard passes by construction.
  3. ``BaseRunSpec.base_lego_specs``             -- the base COMPOSED OF
     Legos (engine change ``b32c53b``): the same unit the tournament
     docks, so the thing we start with and the thing we grow with are the
     same kind.
  4. ``wiring.autofit_batch_plan``               -- THE central VRAM
     autofit. With an explicit ``target_tokens`` it holds the EFFECTIVE
     batch fixed and lets ``accum_steps`` absorb whatever ``micro_batch``
     the card can actually hold.

WHY THIS EXISTS (the failure it is a direct answer to):
``run_kosu_a.build_run_a_base_spec`` hand-derived its architecture --
10 layers, ``38_448_255`` written as a literal, ``micro_batch`` pinned at
128 with autofit switched off. The 2026-08-03 measurement run
(``findings_2026-08-03_g5_first_run.md``) showed the cost: the growth
phase wanted 14.72 GB of a 15.51 GB card BEFORE docking a single Lego,
OOMed on every step, and -- because nothing checks ``steps_used`` -- ran
3.4 hours and 7,140 rounds without taking ONE training step. With autofit
on, "does it fit" stops being a cliff and becomes a throughput question:
``micro_batch`` falls as the model grows, ``accum_steps`` rises, and the
effective batch (hence the swept LR) stays valid.

THE TRAP THIS MODULE EXISTS TO NOT FALL INTO: changing ``micro_batch``
WITHOUT rescaling the learning rate. ``scale_profile.compute_lr_for``
holds ``lr * sqrt(tokens_per_step)`` constant per scale; autofit moves
``micro_batch``, so the LR MUST be recomputed from the plan autofit
actually chose. Skipping that trains a correct architecture at a wrong
LR -- and no test would catch it.

MANUAL, GPU. Nothing here starts a run.
"""
from __future__ import annotations

import dataclasses as dc
import sys
from pathlib import Path
from typing import Any

# The scale machinery lives in the growth-surrogate experiment. One-way
# import (experiments -> experiments) is fine; neither imports the other
# in reverse, and NEITHER is imported by ``evolutionai/``.
_SURROGATE_CODE = (
    Path(__file__).resolve().parents[3]
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
if str(_SURROGATE_CODE) not in sys.path:
    sys.path.insert(0, str(_SURROGATE_CODE))

from evolutionai.config.base_run import BaseRunSpec  # noqa: E402
from evolutionai.config.growth import genesis_hybrid_block_specs  # noqa: E402
from evolutionai.orchestration import wiring  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402


def compose_base_legos(
    *,
    inner_layers: int,
    n_legos: int,
) -> tuple[tuple[dict[str, str], ...], tuple[dict, ...]]:
    """Split the Genesis hybrid layer recipe across ``n_legos`` Lego blocks.

    The per-layer kinds come from ``genesis_hybrid_block_specs`` -- the
    system's OWN base design (bottom layers local, globals at the 25/50/75%
    marks, hyper cross on the deep tail). We do not re-invent the recipe;
    we only choose the container.

    Returns ``(base_blocks, base_lego_specs)``, both length ``n_legos``.
    ``base_blocks`` carries one representative kinds-dict per block (the
    spec boundary requires one entry per block; ``_build_block`` ignores
    it wherever a Lego spec is present, since the Lego brings its own
    inner layers).

    Lego *i* reads the output of every earlier Lego through its hyper
    ports, so the composed base keeps the same information path a grown
    stack would have. Lego 0 has no predecessor and therefore no ports.
    """
    if n_legos < 1:
        raise ValueError(f"n_legos must be >= 1; got {n_legos}")
    if inner_layers < n_legos:
        raise ValueError(
            f"inner_layers ({inner_layers}) must be >= n_legos ({n_legos}); "
            "every Lego needs at least one inner layer"
        )
    layers = genesis_hybrid_block_specs(int(inner_layers))
    # Even split, remainder to the EARLY Legos (the deep tail carries the
    # hyper crosses and is the part the tournament will extend, so a
    # ragged split there would make the grown stack less comparable).
    base, extra = divmod(len(layers), n_legos)
    chunks: list[tuple[dict[str, str], ...]] = []
    cursor = 0
    for i in range(n_legos):
        take = base + (1 if i < extra else 0)
        chunks.append(tuple(dict(x) for x in layers[cursor : cursor + take]))
        cursor += take

    base_blocks = tuple(dict(chunk[0]) for chunk in chunks)
    lego_specs = tuple(
        {
            "spec": {
                "name": f"base_lego_{i + 1}",
                # `[FIX 2026-08-03]` ``cross`` is forced to "none" on a
                # Lego's INNER layers. Two different machineries carry the
                # hyper coupling and mixing them costs real parameters:
                #   * BASE level -- ``MindNetwork.cross_connections`` reads
                #     ``base_blocks[i]["cross"]`` and applies the cross
                #     BETWEEN blocks. That is what genesis_hybrid_block_specs'
                #     "hyper on the deep tail" means, and it still applies:
                #     ``base_blocks`` keeps its verbatim kinds.
                #   * LEGO level -- ``LegoBlockImpl.forward`` adds
                #     ``self.gate(base_taps)`` as a hyper RESIDUAL, driven by
                #     ``hyper_ports``. Its inner stack is
                #     ``for layer in self.inner: h = layer(h)`` (block.py:176-179)
                #     and ``Block.forward`` is attention + ffn only
                #     (block.py:86-89) -- it NEVER touches ``layer.cross``.
                # So an inner layer marked ``cross="hyper"`` CONSTRUCTS a cross
                # projection that is never called. MEASURED before this fix:
                # 4 dead cross modules in Lego 2 = 819,840 parameters that
                # received zero gradient -- 3.6% of a 23M model, allocated,
                # optimizer-tracked, and permanently untrainable.
                "layers": [dict(layer, cross="none") for layer in chunk],
                # Read every earlier Lego. Phase 9b enforces port < dock_idx,
                # so this is exactly the legal set.
                "hyper_ports": list(range(i)),
                # `[FIX 2026-08-03]` A gate with NO ports is a no-op by
                # contract (LegoSpec docstring), but ``_build_gate`` builds it
                # regardless -- MEASURED: Lego 1's plastic gate held 102,400
                # parameters with zero gradient. "static" keeps a no-op gate's
                # parameters OUT of the trainable island, so the optimizer
                # does not carry state for something that cannot move.
                "gate_type": "plastic" if i > 0 else "static",
                "exit_gate": False,
                "exit_gate_max_iters": 2,
                "extras": {},
            }
        }
        for i, chunk in enumerate(chunks)
    )
    return base_blocks, lego_specs


def build_scaled_lego_base_spec(
    scale: float,
    *,
    n_legos: int = 2,
    inner_layers: int = 8,
    device: str = "cuda",
    autofit: bool = True,
    target_vram_gb: float | None = None,
    micro_batch_high: int | None = None,
) -> tuple[Any, BaseRunSpec, Any]:
    """Resolve ``scale`` into a Lego-composed, autofit-sized ``BaseRunSpec``.

    Returns ``(profile, spec, batch_plan)``. ``batch_plan`` is ``None``
    when ``autofit=False``.

    Order matters and each step depends on the one before it:

      1. resolve the scale                -> arch + measured reference count
      2. compose the base out of Legos    -> the param count CHANGES
         (docking gates are real parameters), so it is re-counted from the
         BUILT network rather than carried over from the profile.
      3. autofit against the REAL net     -> the ``micro_batch`` this card
         can actually hold, with ``accum_steps`` absorbing the difference
         so the effective batch stays at the anchor's value.
      4. rescale the LR to the plan       -> see the module docstring.
    """
    import scale_planner  # noqa: PLC0415 -- lazy: pulls the base builder
    from scale_profile import (  # noqa: PLC0415
        anchor_for_scale,
        compute_lr_for,
        resolve_scale,
        training_budget_for,
    )

    profile = resolve_scale(scale)
    spec = scale_planner._base_spec_for(profile)

    base_blocks, lego_specs = compose_base_legos(
        inner_layers=inner_layers, n_legos=n_legos
    )
    spec = dc.replace(
        spec,
        n_layers=n_legos,
        base_blocks=base_blocks,
        base_lego_specs=lego_specs,
        # Placeholder: the strict guard compares against the BUILT count,
        # which we measure two lines below. Carrying the profile's
        # plain-stack count here would fail the guard, because a Lego base
        # has the docking-gate parameters the plain stack does not.
        expected_param_count=0,
    )

    net = build_base_network(spec)
    built = int(sum(p.numel() for p in net.parameters()))
    spec = dc.replace(spec, expected_param_count=built)

    budget = training_budget_for(profile)
    spec = dc.replace(
        spec,
        min_tokens_before_freeze=budget.min_tokens_before_freeze,
        saturation_window_tokens=budget.saturation_window_tokens,
    )

    # -- the effective-batch contract -------------------------------------
    # The anchor (or the frozen spec for a non-anchor scale) defines the
    # effective batch this scale's LR was swept at. Autofit must PRESERVE
    # it: it is free to pick any ``micro_batch`` that fits, and
    # ``accum_steps`` makes up the difference.
    anchor = anchor_for_scale(profile.scale)
    if anchor is not None:
        _anchor_lr, anchor_mb, anchor_accum, anchor_seq = anchor
    else:
        frozen = BaseRunSpec()
        anchor_mb, anchor_accum, anchor_seq = (
            frozen.micro_batch,
            frozen.accum_steps,
            frozen.seq_len,
        )
    effective_tokens = int(anchor_mb) * int(anchor_accum) * int(anchor_seq)

    # ``accum_steps`` cannot go below 1, so a ``micro_batch`` larger than
    # the whole effective batch OVERSHOOTS it -- ``BatchPlan`` documents
    # this ("ceil, not round-down") and it is exactly what we must not
    # allow here: an overshoot silently doubles the effective batch and
    # invalidates the swept LR. MEASURED at scale 4: without this cap
    # autofit chose micro_batch 256 -> 65,536 tok/step against a 32,768
    # target. Capping the search at one full effective batch turns the
    # knob into what it is supposed to be -- fill up to the effective
    # batch, let accum absorb the rest -- and keeps the contract as the
    # model grows: when 128 stops fitting, autofit picks 64 and accum
    # becomes 2, with the effective batch UNCHANGED.
    effective_cap = max(1, effective_tokens // int(spec.seq_len))
    micro_batch_high = (
        effective_cap
        if micro_batch_high is None
        else min(int(micro_batch_high), effective_cap)
    )

    plan = None
    if autofit:
        import torch  # noqa: PLC0415

        from evolutionai.training.optimizer.sf_normuon import (  # noqa: PLC0415
            SFNorMuonFactory,
        )

        # The probe measures REAL VRAM with the REAL optimizer state
        # resident, so the net must live on the device it will train on.
        # ``build_base_network`` returns a CPU net.
        if str(device) != "cpu":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"autofit requested on device={device!r} but CUDA is not "
                    "available; a silent CPU fallback would measure a batch "
                    "plan that has nothing to do with the training card."
                )
            net = net.to(device)

        plan = wiring.autofit_batch_plan(
            net,
            optimizer_factory=SFNorMuonFactory(warmup=int(spec.warmup_steps)),
            seq_len=int(spec.seq_len),
            perf_fast=bool(spec.perf_fast),
            device=str(device),
            target_vram_gb=target_vram_gb,
            target_tokens=effective_tokens,
            micro_batch_high=micro_batch_high,
            # The live base/growth loop disables activation checkpointing
            # when ``compile_model=True``. Probe the same path; the
            # default engine probe uses checkpointing for generic callers.
            checkpoint_blocks=not bool(spec.compile_model),
        )
        # Snap DOWN to a micro_batch that DIVIDES the effective batch.
        # ``BatchPlan`` computes ``accum = ceil(target / (mb*seq))``, so a
        # micro_batch that does not divide evenly overshoots: MEASURED at
        # scale 4 with a 3 GB target, autofit picked 89 -> accum 2 ->
        # 45,568 tok/step against a 32,768 target (+39%). The effective
        # batch is the quantity the LR sweep is tied to; it has to be
        # EXACT, not approximately preserved. Snapping down is always
        # safe -- a smaller micro_batch cannot need more VRAM than the
        # one the probe already accepted.
        chosen = int(plan.micro_batch)
        divisors = [d for d in range(1, effective_cap + 1) if effective_cap % d == 0]
        snapped = max(d for d in divisors if d <= chosen)
        accum = effective_cap // snapped
        spec = dc.replace(spec, micro_batch=snapped, accum_steps=accum)
        plan = dc.replace(
            plan,
            micro_batch=snapped,
            accum_steps=accum,
            effective_tokens=snapped * accum * int(spec.seq_len),
        )

    # -- LR follows the batch geometry, ALWAYS ----------------------------
    # Not optional and not cosmetic: ``lr * sqrt(tokens_per_step)`` is the
    # constant this project swept. Autofit just moved ``micro_batch``, so
    # the anchor LR no longer applies verbatim.
    spec = dc.replace(
        spec,
        lr=compute_lr_for(
            profile.scale,
            micro_batch=int(spec.micro_batch),
            accum_steps=int(spec.accum_steps),
            seq_len=int(spec.seq_len),
        ),
    )
    return profile, spec, plan


def describe(profile: Any, spec: BaseRunSpec, plan: Any) -> str:
    """One-screen human summary. Measurements only; no verdict."""
    inner = sum(
        len((entry.get("spec") or {}).get("layers") or ())
        for entry in (spec.base_lego_specs or ())
    )
    lines = [
        f"scale            : {profile.scale} [{profile.validation_status}]"
        f"  path={profile.scale_path_id}",
        f"arch             : dim{spec.dim} heads{spec.n_heads} head_dim{spec.head_dim}"
        f" ffn_mult{spec.ffn_mult} emb_rank{spec.factorized_emb_rank}"
        f" seq{spec.seq_len}",
        f"base composition : {spec.n_layers} lego, {inner} inner layers"
        f"  ports={[list((e.get('spec') or {}).get('hyper_ports') or []) for e in (spec.base_lego_specs or ())]}",
        f"params           : built {spec.expected_param_count:,}"
        f"  | scale target {profile.target_param_count:,}"
        f"  | plain-stack ref {profile.built_param_count:,}",
        f"lego budget      : {profile.intended_lego_budget()}  depth {profile.lego_depth_range}",
        f"probe ladder     : {profile.probe_ladder}  island_warmup {profile.island_warmup}",
    ]
    if plan is None:
        lines.append(
            f"batch            : micro_batch {spec.micro_batch}"
            f" accum {spec.accum_steps} (autofit OFF)"
        )
    else:
        lines.append(
            f"batch (autofit)  : micro_batch {plan.micro_batch}"
            f" accum {plan.accum_steps}"
            f" -> effective {plan.effective_tokens:,} tok/step"
            f" (target {plan.target_tokens_per_step:,})"
        )
    lines.append(
        f"lr               : {spec.lr}  (rescaled to the chosen batch geometry)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Resolve + build + autofit, print the summary. Trains NOTHING."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Resolve a scale into a Lego-composed base spec (MANUAL, GPU). "
        "Builds and measures; never trains."
    )
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--legos", type=int, default=2)
    ap.add_argument("--inner-layers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-autofit", action="store_true")
    args = ap.parse_args(argv)

    profile, spec, plan = build_scaled_lego_base_spec(
        args.scale,
        n_legos=args.legos,
        inner_layers=args.inner_layers,
        device=args.device,
        autofit=not args.no_autofit,
    )
    print(describe(profile, spec, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
