# Plan: eliminate the base-model double-block (~2x compute + ~2x params)

Status: PLAN ONLY. The running bf16 growth campaign is NOT touched -- this is for
the NEXT campaign. No code in this document is applied yet.

## 1. Problem (verified, not assumed)
Direct instantiation of the campaign model shows every layer is
`MaskedBlock(base=Block, new=Block)` with `_mask_val=1.0` (network.py
`_build_block`, the `lego_spec is None` "plain" branch). At mask=1,
`MaskedBlock.forward` computes `base(x)`, **discards it**, computes `new(x)`,
returns `new(x)`. Consequences:
- **~2x block compute** every step (base forward is pure waste).
- **~2x PARAM surface**: `base` is a full trainable Block. NOTE (correcting the
  first draft): the optimizer state is NOT ~2x -- NorMuon/embedding-aware/SF all
  do `if p.grad is None: continue` before allocating `momentum_buffer`/
  `exp_avg_sq` (embedding_aware_normuon.py:190-197), and the dead `base` gets no
  gradient (its output is discarded), so it accrues NO optimizer state. The waste
  is param MEMORY (~2x) + COMPUTE (~2x), not optimizer state.
Measured proxy: the base model is ~2x larger (params) and ~2x slower (compute).

## 2. Why it is built this way (Stage 0 must confirm)
The docstring calls `MaskedBlock(Block, Block)` the "legacy plain" form and says
"`None` means plain; a dict means Lego." So `lego_spec=None` was *intended* to
mean a plain layer, but the implementation wraps it in a dual-branch MaskedBlock
anyway. Likely original intent: keep every layer uniformly a MaskedBlock so any
layer could later be re-docked. **But growth only ever APPENDS new
`MaskedBlock(IdentityBlock, LegoBlockImpl)` layers at the end of the stack
(growth_controller); it never re-docks an existing layer.** So the dual-branch
capability on base layers is unused -> dead weight. Stage 0 confirms this against
git history before we commit.

## 3. Why a bare Block at the base is viable (evidence)
The codebase already treats "MaskedBlock or bare block" as a first-class union:
`new = blk.new if isinstance(blk, MaskedBlock) else blk` appears at network.py
107 / 321 / 491 / 559 / 595, and record.py `_read_axis` / snapshot.py unwrap
both forms. The per-block forward passes `base_taps` that a plain block ignores.
So replacing the base layers' `MaskedBlock(Block, Block)` with a bare `Block`
should fall through every existing `else blk` path. Growth is unaffected (it
appends its own MaskedBlocks).

## 4. Recommended solution
**Build base layers as bare `Block`; reserve `MaskedBlock` for the Lego/docked
form only (`MaskedBlock(IdentityBlock, LegoBlockImpl)`).** This removes BOTH the
compute waste and the dead params at the root, and aligns the code with its own
"None means plain" docstring. The active computation is unchanged (it was already
the `new` branch); only the dead `base` branch is removed.

## 5. Staged implementation (each stage is its own gated commit)

### Stage 0 -- Confirm + enumerate (no code)
- `git log`/blame on `_build_block` + the "legacy plain" comment: was the
  dual-branch base ever load-bearing? If a reason surfaces, revise this plan.
- Enumerate every consumer of `.blocks[i]`. The READS are already covered by the
  `else blk` fallbacks -- that is why bare Block looks safe. The REAL break risk
  is a WRITER: code that ASSIGNS to `.base`/`.new` on a base layer, or that
  assumes every layer has a `_mask_val` to MUTATE (freeze / snapshot / rollback).
  Grep for assignments + mask-mutation specifically, not just reads:
  `\.base\s*=`, `\.new\s*=`, `_mask_val\s*=`, `set_mask`, `crystallize`.
- Decide bare-Block (preferred) vs keep-wrapper-single-branch (fallback if a
  hard MaskedBlock dependency is found).

### Stage 1 -- Compute-only quick win (low risk, OUTPUT-identical)
Early-return in `MaskedBlock.forward`: `mask==1 -> return new(x)`,
`mask==0 -> return base(x)`, else blend BOTH (the docking ramp -- must be
preserved). This halves block compute on the CURRENT architecture immediately,
without the restructure. Leaves dead params (Stage 2 removes them).
- **Output equivalence is "byte-identical on the CURRENT deterministic axes"**,
  NOT unconditionally: skipping the `base` branch also skips whatever RNG/state
  it would have advanced. Today the axes are deterministic (softmax attention
  `dropout_p=0.0`, no stateful axis), so output is byte-identical. If a
  dropout/stateful axis is ever added, the base branch's state advance must be
  reproduced or this guarantee is void -- note it in the code.
- New wrapper unit test (CPU, no GPU): assert mask==0 calls ONLY base, mask==1
  calls ONLY new, 0<mask<1 calls BOTH (spy/counter on two tiny stub-free real
  blocks). Gate: that test + function-preserving + island-seam + growth-cycle +
  full suite. Value: gives the next campaign the ~2x speed even if Stage 2 slips.
- Ship Stage 1 as its OWN commit (MaskedBlock.forward + the wrapper test only).

### Stage 2 -- Root fix: bare Block base (removes dead params)
- `_build_block`: when `lego_spec is None`, return a bare `Block(...)` (the
  current `new` config) instead of `MaskedBlock(Block, Block)`. Return type +
  docstring become `Block | MaskedBlock` (no longer MaskedBlock-only).
- **REQUIRED (the gap the first plan missed): forward dispatch.** `Block.forward`
  takes only `(x)`, but `MindNetwork.forward` (network.py:438) and
  `forward_up_to_layer` call `blk(x, base_taps)`, and the checkpoint path calls
  `_ckpt(blk, x, base_taps, ...)`. A bare Block crashes on the extra arg. Add a
  dispatch in BOTH forward paths AND the checkpoint branch:
  `MaskedBlock -> blk(x, base_taps)`, bare `Block -> blk(x)` (a tiny
  `isinstance`/`_compute_base_taps`-aware helper). This is mandatory, not
  optional.
- **Test-contract migration (these assume a MaskedBlock at base; update to the
  Block|MaskedBlock union -- the code is right, the test contract is stale):**
  `tests/unit/test_network.py:96` (mask list over all blocks; the `hasattr`
  guard may already cope -- verify the length assertion),
  `tests/unit/evolution/test_snapshot.py:188` (expects `net.blocks[0]` is a
  MaskedBlock), `tests/unit/model/test_a7_cross_prior_flow.py:120` (patches
  `.base.cross` / `.new.cross` directly). Grep again before Stage 2 for any
  others.
- Fix any consumer Stage 0 flagged as MaskedBlock-only (writers especially).
- Snapshot/rollback: a bare Block has no `_mask_val`; confirm snapshot skips it
  cleanly (the mask-restore hook is MaskedBlock-only by design).
- ArchitectureRecord: confirm round-trip with a MIXED stack (bare-Block base +
  appended MaskedBlock(Identity, Lego) grown layers) -- the #6 round-trip + #1
  snapshot invariants must still hold.

### Stage 3 -- Validate + measure (GPU, when free)
- Gates: full suite, function-preserving (#2), island-seam (base byte-frozen),
  growth-cycle (+blocks, rollback byte-exact), record round-trip, resume
  byte-exact.
- Measure on the campaign config: param count (DEFINITELY ~1/2 -- the hard
  acceptance number), step time (expect ~2x faster), peak VRAM, and optimizer
  state size MEASURED separately (do NOT assume it halves -- the dead base had
  no state). Plus a short loss-curve vs the old structure.
  ACCEPTANCE IS "EQUIVALENT TRAJECTORY", NOT BYTE-IDENTICAL: building one bare
  `Block` consumes the init RNG stream differently from `MaskedBlock(Block,
  Block)`, so the lean model's weights differ from the old `new` branch; the
  TRAINING DYNAMICS are unchanged (the dead `base` never had gradient) but the
  curves will not overlay exactly. Stating this up front prevents a non-issue
  reading as a regression.
- Re-run `find_max_batch.py` (smaller/faster model -> even larger fillable
  batch).

## 6. Risks
- A hidden consumer that hard-requires `.base` on every layer (Stage 0 catches).
- Checkpoint compatibility: the new structure has fewer params, so the RUNNING
  campaign's checkpoint will NOT resume into it -- acceptable (exploratory; the
  fix is for fresh models). Document the break.
- Growth's function-preserving contract is the load-bearing test; do not weaken
  it to make a stage pass.

## 6b. Stage 1 vs Stage 2 -- not a monolith (user's call)
The felt pain is SPEED. **Stage 1 alone solves it**: ~2x compute back, output-
identical, low risk -- enough for the next campaign. **Stage 2 is the proper
finish** (removes the dead params/optimizer state) but is higher risk and a
fresh-model-only change. Stage 2 is NOT mandatory to get the speed win. Open
question for the user: do Stage 2 now, or AFTER the current campaign's results
are in? The lean model is only needed for the next campaign, so there is no
urgency to restructure before we have read what this campaign produces.

## 7. Sequencing vs the live campaign
Do NOT restart the running campaign. Apply Stage 1 (+ Stage 2 if Stage 0 is
clean) as gated commits when the GPU is free, then the NEXT campaign launches on
the lean model. Pair this with the SAFE perf batch in
`docs/audits/2026-06-28-perf-backlog.md` (profiler per-step sync, RoPE cache,
zero_grad, liger packaging) -- one gated batch, not a per-item storm.
