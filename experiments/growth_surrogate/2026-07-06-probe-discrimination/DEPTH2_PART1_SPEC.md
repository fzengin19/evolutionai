# SPEC — Depth-2 Part 1: grown-base builder (experiments-lane ONLY)

## Goal
Add a helper that takes a scale-X base checkpoint plus one (or more) committed
Lego spec(s), docks the lego(s) onto the base via the growth-controller
`_append_lego` path, and persists the GROWN model together with the lego specs
needed to reconstruct it. Add a MATCHING loader `load_grown_base` that rebuilds
the grown net and loads its weights. This is Part 1 INFRASTRUCTURE ONLY.

IMPORTANT scope clarifications (from spec-critic 20260727):
- The existing `base_loader.load_base` builds a FIXED n_layers shell with strict
  arch validation; an L+1-block grown checkpoint would hard-fail it. That is
  EXPECTED. The grown checkpoint is read ONLY by the NEW `load_grown_base` in this
  file. Do NOT touch `load_base`. Wiring the factory to call `load_grown_base` is
  Part 2, NOT this task.
- The REAL commit/dock path is `inject.make_controller(...)` + `ctrl._append_lego(
  lego_spec)`. Do NOT use `inject.dock_freeze_island` — it is probe-specific
  (island-only re-tighten + `apply_pathology`), NOT the live commit behavior we
  want here. Do NOT call `apply_pathology`, do NOT re-tighten freeze.
- No factory loop changes, no engine (`evolutionai/`) changes.

## Absolute constraints (violating any = reject)
1. **Touch ONLY** `experiments/growth_surrogate/2026-07-06-probe-discrimination/code/`.
   Do NOT modify anything under `evolutionai/` or `scripts/`. The experiment lane
   MAY import `evolutionai/`; it must NEVER edit it. (import-linter `experiments_forbidden`.)
2. Use the engine's OWN objects by INJECTION — `GrowthControllerImpl`,
   `build_base_network`, `AtomicCheckpointStore`, `load_base`. Do NOT copy/reimplement
   engine logic. Do NOT monkey-patch engine symbols.
3. No knob creep: no new CLI flags on production entrypoints. The helper is a
   plain importable function called from the experiment's own code.
4. ASCII only in source (naming gate). No banned tokens (`final`, `smoke`, `-v1`,
   version suffixes). Run `scripts/check_naming.py` — must stay green.
5. Do NOT start/stop/restart any process. A data-collection factory is running on
   the GPU right now; tests MUST run on CPU (`device="cpu"`), small (scale_1).

## What to build
New file: `code/grown_base_builder.py` with two functions.

### `build_grown_base(base_ckpt, lego_specs, spec, out_ckpt, *, device="cpu")`
- **Element type is `LegoSpec`.** `lego_specs: Sequence[LegoSpec]`. The test mints
  candidates via `random_legos.generate(...)` which returns `GeneratedCandidate`
  objects — the caller passes `candidate.spec` (a `LegoSpec`) into this function,
  NOT the candidate. Keep this function's contract purely on `LegoSpec`.
- Load the base with `base_loader.load_base(base_ckpt, spec, device)` → `(net, extra)`.
  `extra` carries `val_stream` (REQUIRED — raise a clear error if absent).
- Create ONE controller with `inject.make_controller(net, spec)`. For each
  `LegoSpec` in `lego_specs` (in order): `ctrl._append_lego(lego_spec)`. This is
  the live dock (hyper_ports / learnable gate / companion cross produced exactly
  as commit does). Do NOT call `apply_pathology`, do NOT `_freeze_base_params`,
  do NOT re-tighten to island-only — this is a GROWN BASE, not a probe. Keep the
  identity-init lego (function-preserving); NO island training in Part 1.
- Persist with `AtomicCheckpointStore().save(...)` to `out_ckpt`. FIRST verify the
  store accepts an L+1-block net (its `architecture_record()` must describe the
  grown net without raising); if the store's arch validation rejects a grown net,
  STOP and report it as a blocking finding rather than working around it. The
  `extra` payload MUST carry: the ORIGINAL `val_stream` verbatim; a NEW key
  `committed_lego_specs` = each docked `LegoSpec` serialized to a dict via an
  EXPLICIT, documented schema (name, layers, hyper_ports, gate_type — everything
  `_append_lego` needs to reproduce the block identically); and `base_ckpt_sha256`.
- Return the written path.

### `load_grown_base(grown_ckpt, spec, *, device="cpu")`
- Build a fresh `build_base_network(spec)` shell (base n_layers).
- Read `committed_lego_specs` from the checkpoint extra; rebuild each `LegoSpec`
  from its dict and re-dock via the SAME `inject.make_controller` + `_append_lego`
  path and SAME ORDER as the builder, so the shell's block/param layout matches
  the saved state_dict key-for-key. THEN load the saved weights (`strict=True`
  must succeed — a key mismatch is a hard failure to report, not to relax).
- Return `(grown_net, extra)`; `extra` still carries `val_stream` and
  `committed_lego_specs`. `len(grown_net.blocks) == base_n_layers + len(lego_specs)`.

## Test (pytest-free accept script, GPU-free, `code/accept_grown_base.py`)
Anchor the repo root the SAME way sibling accept scripts do (a `REPO`/`ROOT`
`Path(...).resolve().parents[...]` constant, NOT a bare relative `runs/...`).
Skip cleanly (print SKIP + exit 0) if the base ckpt is absent, so it never fails
a machine without the artifact. Using scale_1 (`scaled_spec(1)`), the base ckpt
`REPO/runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt`, CPU:
1. Mint ONE candidate via `random_legos.generate(...)` (fixed seed); take
   `candidate.spec` (a `LegoSpec`).
2. `build_grown_base(base_ckpt, [spec_of_lego], spec, tmp_out)` writes a checkpoint.
3. `load_grown_base(tmp_out, spec)` returns a net with `len(blocks) == 8`
   (base 7 + 1); `extra["val_stream"]` present. Assert val_stream EQUALITY by
   comparing the serialized payload (e.g. equal `json.dumps`/`repr` of the payload
   dict), NOT tensor allclose — define the equality explicitly.
4. Round-trip weight identity: for every FLOATING-POINT parameter/buffer, the
   reloaded grown net matches the builder's grown net (`torch.allclose`); integer
   buffers compared with `torch.equal`. State-dict KEYS must match exactly.
5. Forward pass on a small random token batch → finite logits shape `(B, T, vocab)`.
Print `ACCEPT: grown_base GREEN` on success; nonzero exit on any failure.

## Definition of done
- `accept_grown_base.py` prints GREEN on CPU (or a clean SKIP if the ckpt is absent).
- `scripts/check_naming.py` green; `ruff check code/grown_base_builder.py code/accept_grown_base.py` clean.
- Import-linter `experiments_forbidden` still green (no engine edits).
- `island_steps`/island training is OUT OF SCOPE for Part 1 (controller here has
  `train_loop=None`; there is no wired training symbol). Identity-init grown base
  only. If the checkpoint store's arch validation rejects an L+1-block net, report
  that as the single blocking finding for Part 2 to resolve — do NOT hack around it.
