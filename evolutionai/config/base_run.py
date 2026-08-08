"""THE frozen base-run profile (base plan, docs/plans/2026-07-02-base-plan.md).

NO KNOB CREEP RULE: nothing in this file is a user knob. Every constant
below changes ONLY by editing this file (and the plan) in a deliberate
commit. The runner (``scripts/train_base.py``) exposes exactly ONE CLI
flag (--run-dir; resume is automatic); architecture, optimizer, token budget,
cadences and perf toggles are never asked from the user at launch time.

``BASE_RUN_SPEC`` is the single instance the long run reads. The
``optimizer`` field is a RECORD (it lands in the checkpoint's spec
snapshot), not a dispatch switch -- the runner hardcodes the sf_normuon
factory. ``lr`` starts as ``None``: the eta-sweep winner (Phase 1) is
committed here, and the runner refuses to launch while it is unset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evolutionai.config.growth import genesis_hybrid_block_specs


@dataclass(frozen=True)
class BaseRunSpec:
    """Immutable value object holding every base-run constant.

    Phase A1 delta (SPEC v2 — product-line phase A1):
      - ``base_blocks`` is the EXPLICIT per-layer Lego-block list the
        frozen base network is built from. It promotes the value
        produced by ``genesis_hybrid_block_specs(n)`` from a
        builder-internal helper to a first-class spec field.
        ``n_layers`` is DERIVED from ``len(base_blocks)`` -- the spec
        boundary keeps one source of truth (the block list). The legacy
        ``n_layers`` field is retained for backward compatibility with
        every caller that threads it explicitly; ``__post_init__``
        validates equality and fails loud.
      - ``trainable_window_blocks`` is the active-trainable window
        size N. After every growth commit, only the LAST N blocks
        train; the prefix is frozen (requires_grad=False, dropped from
        optimizer state + param_groups) and excluded from autograd
        via ``MindNetwork.forward_split_for_backward`` +
        ``TrainLoop.set_island_start_idx(len(blocks) - N)``. Before
        the first growth commit, the window is INACTIVE: every block
        trains (the from-scratch product pretraining phase). Default
        N=2 per the council-approved design doc (2026-07-20).
    """

    # -- architecture (irreversible once the base is frozen) -------------
    # 2026-07-05 redesign (docs/plans/2026-07-05-new-base-redesign-plan.md):
    # full-active ~57.4M -- dim 320->448, 14->16 layers, FFN 2x->3x, rank
    # 192->320, and the base is built with a PARAMETERLESS IdentityBlock /
    # none-cross base branch (was a dead Block/hyper twin = 40.6% of params).
    dim: int = 448
    n_layers: int = 16
    head_dim: int = 64
    n_heads: int = 7
    # Phase A1: per-layer block list the base is built from (single source
    # of truth). Left unset, ``__post_init__`` derives it as
    # ``genesis_hybrid_block_specs(n_layers)`` -- the pre-A1 Genesis
    # memory-hierarchy exactly, so the byte-level builder identity is
    # preserved. An EXPLICIT list must agree with ``n_layers``.
    base_blocks: tuple[dict[str, str], ...] | None = None
    # 2026-08-03: OPTIONAL per-block Lego composition for the base itself.
    # ``None`` (the default, and what the frozen production base uses)
    # means every base block is a plain ``MaskedBlock`` -- byte-identical
    # to the pre-2026-08-03 base. When supplied it MUST have one entry
    # per ``base_blocks`` entry: ``None`` keeps that position plain, a
    # dict whose ``spec`` sub-key carries ``LegoSpec`` fields builds a
    # ``LegoBlockImpl`` there.
    #
    # This exists so a base can be COMPOSED OF Legos -- the same unit the
    # growth tournament docks -- instead of only being grown ONTO. The
    # capability was already in ``MindNetwork``; the spec boundary is what
    # was missing. Note ``n_layers`` stays the BLOCK count; the residual
    # init depth is the total INNER-layer count and is derived in
    # ``wiring.build_base_network``, not stored here.
    base_lego_specs: tuple[dict | None, ...] | None = None
    # Phase A1: the active-trainable window N. After every growth commit
    # the LAST N blocks are the only trainable island; the prefix is
    # frozen and excluded from autograd. Before the first growth commit
    # the window is inactive (full from-scratch base pretraining).
    trainable_window_blocks: int = 2
    qk_norm: bool = True
    ffn_mult: int = 3
    factorized_emb_rank: int = 320
    # Drift guard: the runner refuses to launch if the built network's
    # parameter count is not exactly this (measured at dim448/16L/rank320,
    # both dead twins dropped -- truly all-active).
    expected_param_count: int = 57_364_307
    vocab_size: int = 26112
    # seq_len 2048 -> 256 (2026-07-05, experiments/base_config_isolation OFAT):
    # the tiny-OFAT confirmed the driver of the 33M's edge is OPTIMIZER STEPS,
    # not the tokenizer. Short seq + mb256/accum1 (see below) gives tok/step
    # 65,536 => ~5x more updates than the old 327,680 for the 20B budget while
    # REFILLING the GPU. LR 0.01 UNCHANGED (rule); the 2000-step warmup covers
    # the noisier seq-256 gradient the 2048-swept lr was not sized for.
    seq_len: int = 256
    # Sparse-axis constants -- mirrors of the class defaults in
    # evolutionai/model/axes/attention/sparse.py (config may not import
    # the model layer; a test locks the two sites together).
    sparse_window: int = 128
    sparse_anchor_period: int = 16

    # -- optimizer --------------------------------------------------------
    optimizer: str = "sf_normuon"  # recorded, not dispatched
    weight_decay: float = 0.05
    # Eta-sweep winner (experiments/base_eta/2026-07-02-sweep,
    # winner.json): 0.01 beat 0.005 at the whole pinned budget (closing
    # fixed-stream val 4.2810 vs 4.2925, 0.27% relative -- outside the
    # 0.2% tie margin; CRN digest-identical arms; 0.02 diverged).
    # Committed by this deliberate spec commit.
    lr: float | None = 0.01
    # LR warmup (2026-07-05): sf_normuon's built-in eta-ramp
    # (eta_t = lr * min(1, t/warmup_steps)); schedule-free's c_t averaging
    # down-weights warmup steps correctly, so this is the paper-correct way
    # to warm up without breaking schedule-free. Added because seq_len 256
    # makes the per-step gradient noisier than the 2048 regime lr=0.01 was
    # swept in -- ramping in over ~2000 steps de-risks an early-step blow-up.
    warmup_steps: int = 2000
    torch_seed: int = 42

    # -- token budget (sampled, not epochs) -------------------------------
    # ``None`` means no token ceiling: the run stops only through the
    # pre-registered saturation rule or an operator STOP sentinel.
    target_tokens: int | None = 20_000_000_000
    min_tokens_before_freeze: int = 8_000_000_000
    saturation_window_tokens: int = 2_000_000_000
    saturation_improvement: float = 0.003

    # -- cadences ----------------------------------------------------------
    eval_every_steps: int = 1000
    val_batches: int = 40
    val_batch_size: int = 8
    val_stream_seed: int = 0
    ckpt_interval_s: float = 1800.0
    # 0 == keep EVERY periodic checkpoint (never delete the old ones), so the
    # full training history stays on disk and every past step can be re-scored
    # / re-served later. ~500 MB per file; watch free space over a long run.
    ckpt_keep: int = 0
    grad_telemetry_every: int = 100

    # -- perf (ALWAYS ON -- no off switch exists) --------------------------
    perf_fast: bool = True
    autofit_target_vram_gb: float = 14.0
    autofit_micro_batch_high: int = 256
    # torch.compile + activation-recompute OFF (perf plan 2026-07-03,
    # experiments/perf/2026-07-03-compile-nockpt-2x): recompute inserts a HOP
    # boundary that both BLOCKS inductor fusion (compile+recompute = +0.6%)
    # and is numerically BROKEN under compile (pytorch#166926 -- diverges).
    # compile + no-recompute measured 2.27x (45k -> 102k tok/s) at 14.30 GB.
    # No-recompute forces a small micro_batch (eager no-recompute OOMs). At
    # seq_len 2048 the fill point was mb32 (32*2048 = 65,536 tok/micro-batch,
    # 14.3 GB); the old NaN history (eff-batch 64 seq unstable, 160 stable)
    # was at 2048.
    #
    # 2026-07-05 (new 57.4M base): fill point measured with the REAL runner
    # (fused Liger CE -- no logits materialised -- + compile + sf_normuon),
    # seq256, 16 GB card, peak reserved:
    #   mb 96 -> 10.97 GB ; mb 112 -> 12.61 GB ; mb 120 -> 15.48 GB ;
    #   mb 128 -> 15.69 GB. A sharp jump past mb112 (allocator boundary)
    # leaves mb120+ with no margin -> OOM risk over a multi-day run. So
    # micro_batch = 112 (12.61 GB, ~3.4 GB headroom for val/fragmentation)
    # and accum_steps = 1 (the earlier AdamW probe over-estimated VRAM and
    # under-filled; accum=1 gives the MOST optimizer updates, the OFAT
    # driver). Effective batch = 112 sequences; tok/step = 112*256 =
    # 28,672. The 2000-step warmup covers the smaller-batch gradient noise;
    # if an early loss spike appears, raise accum to 2 (eff-batch 224).
    compile_model: bool = True
    micro_batch: int = 128
    accum_steps: int = 1

    def __post_init__(self) -> None:
        """Validate the A1 single-source-of-truth invariants.

        ``len(base_blocks) == n_layers``: the per-layer list is the
        authoritative spec. Left unset (``None``), the list is DERIVED
        as ``genesis_hybrid_block_specs(n_layers)`` -- the two fields
        agree by construction. An EXPLICIT ``base_blocks`` that
        disagrees with ``n_layers`` fails loud.

        ``trainable_window_blocks >= 1``: a window of size zero would
        freeze the entire network on the first commit, which is
        nonsensical (no trainable island to drive the integrate).
        """
        if self.base_blocks is None:
            object.__setattr__(
                self,
                "base_blocks",
                genesis_hybrid_block_specs(int(self.n_layers)),
            )
        elif len(self.base_blocks) != int(self.n_layers):
            if tuple(self.base_blocks) == genesis_hybrid_block_specs(len(self.base_blocks)):
                # An untouched DERIVED default carried through
                # ``dataclasses.replace(spec, n_layers=...)`` (replace
                # re-passes every field, including the derived list):
                # re-derive for the new depth instead of failing.
                object.__setattr__(
                    self,
                    "base_blocks",
                    genesis_hybrid_block_specs(int(self.n_layers)),
                )
            else:
                raise ValueError(
                    f"BaseRunSpec: n_layers={self.n_layers} disagrees with "
                    f"len(base_blocks)={len(self.base_blocks)}; the per-layer "
                    "block list is the single source of truth. Update one or "
                    "the other so the two agree."
                )
        if int(self.trainable_window_blocks) < 1:
            raise ValueError(
                f"BaseRunSpec: trainable_window_blocks must be >= 1; "
                f"got {self.trainable_window_blocks}"
            )
        # 2026-08-03: the Lego composition, when given, is per BLOCK. A
        # length mismatch must fail loud rather than silently truncate --
        # a short list would leave trailing blocks plain and the built
        # network would quietly differ from the spec it claims to be.
        if self.base_lego_specs is not None and len(self.base_lego_specs) != len(
            self.base_blocks or ()
        ):
            raise ValueError(
                f"BaseRunSpec: len(base_lego_specs)="
                f"{len(self.base_lego_specs)} disagrees with "
                f"len(base_blocks)={len(self.base_blocks or ())}; the Lego "
                "composition carries ONE entry per base block (None keeps "
                "that position a plain block)."
            )


BASE_RUN_SPEC = BaseRunSpec()
