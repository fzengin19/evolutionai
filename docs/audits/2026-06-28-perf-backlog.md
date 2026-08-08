# Performance backlog -- triaged (2026-06-28)

From a second external review while the bf16 growth campaign was running. Triaged
into apply-when-GPU-frees vs needs-own-validation vs design-decision. The
campaign was NOT restarted for any of this (it is correct -- causal, single-model,
bf16, real eval -- only ~2x slow; the 2x is for the NEXT campaign).

## SAFE -- behavior-preserving (apply as ONE suite-gated batch when GPU is free)
| # | Item | Location | Why safe |
|---|------|----------|----------|
| S1 | Profiler per-step `torch.cuda.synchronize()` -> sync only at log/eval boundaries | profiler.py:178 (`sync_each_step=True` default), loop.py:276 wraps every step | Observability overhead; training numerics unchanged. NOT blind-off -- the slowness watchdog still needs *some* timing (sample, or sync at log/eval cadence). Prior art: normuon launch-cost fix (sync@log/val). Biggest live win -- the campaign syncs every step now. |
| S2 | `zero_grad(set_to_none=True)` | loop.py:140 | Same math, frees grad tensors. |
| S3 | RoPE cos/sin cache keyed by (seq_len,dtype,device,offset) | rope.py:56 | Pure recompute skip; identical values. |
| S4 | Add `liger-kernel` to pyproject optional-deps | pyproject.toml:26 | Packaging only; perf_fast path already imports it lazily. |

## MaskedBlock 2x -- REAL, but a DESIGN decision (needs user call, not a reflex patch)
- VERIFIED by direct instantiation: the campaign's `_build_model` builds every
  layer as `MaskedBlock(base=Block, new=Block)` with `_mask_val=1.0` (network.py
  `_build_block`, plain branch when `lego_spec is None`). At mask=1 `forward`
  computes `base(x)` then DISCARDS it and returns `new(x)` -> ~2x block compute,
  and `base` holds a full set of trainable params that get NO gradient (output
  unused) yet still sit in the optimizer = ~2x param/optimizer-state surface.
- (An earlier note wrongly said base was an `IdentityBlock`; that is the *Lego*
  form used after docking, not how the BASE model is built. Corrected.)
- Two parts:
  - **Compute:** an early-return in `MaskedBlock.forward` (mask=1 -> call only
    `new`; mask=0 -> only `base`; 0<mask<1 -> blend both) is OUTPUT-identical, so
    loss is unchanged -- but it touches the growth hot path, so the gate is the
    island-seam / growth-cycle / function-preserving tests, not a glance.
  - **Params/state (the real waste):** why is the base model double-blocked with
    half its params dead? The deeper fix is "don't build the base as
    MaskedBlock(Block,Block)" -- an architecture change. **DECISION FOR USER.**

## NOT safe -- each needs its own validation (do NOT lump into the safe batch)
- perf_fast as default + eval-path fused-CE/bf16 (evaluator.py:91): changes the
  growth saturation/rollback decision values -> can alter what the engine does.
- grad_guard per-step `.item()` syncs -> sampling/async: changes NaN-safety
  semantics (grad_guard.py:55/76/82).
- Data prefetch + pinned/non_blocking H2D (corpus.py:56, loop.py:138,
  prefetch.py exists-unused): concurrency; correctness needs care.
- `prior` retention every layer (network.py:432/445): keeps all pre-block
  activations live; a port-aware ring is better but is a real refactor.
- No-port Lego gate dead param (docking.py:132): `PlasticHyperGate(n_ports=0)`
  still builds a trainable `Linear`; only matters for hyper-less Legos.
- **FreezeController.step() never called (freeze_controller.py:111):** this is a
  FEATURE GAP, not a perf tweak -- the planned periodic thaw/consolidate regime
  is not actually running. Changes growth behavior; validate separately.
- Checkpoint save is sync CPU-copy + fsync on the train thread (checkpoint.py:50);
  Profiler keeps unbounded sample lists (profiler.py:57); run_profile.py is not
  representative (seq=64, AdamW, full logits).

## Future inference note (not a training issue)
- The RoPE `_cos_sin` cache (added 2026-06-28) is keyed by
  `(last_dim, seq_len, offset, dtype, device)`. In TRAINING `offset` is stable,
  so the cache stays tiny. In autoregressive GENERATION `offset` increments per
  token -> unbounded cache growth. Add an LRU bound or offset-agnostic table
  (cache the full-length table once, slice per offset) when the inference path
  lands. Harmless for the campaign.

## Rule going forward
Triage external reviews into this file; apply the SAFE batch at one gated moment;
take design/feature items to the user. Do not launch a work-storm per review.
