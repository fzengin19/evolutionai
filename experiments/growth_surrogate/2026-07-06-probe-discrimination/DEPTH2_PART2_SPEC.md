# SPEC — Depth-2 Part 2: factory can OPTIONALLY probe on a grown base

## Goal
Let the data-collection factory (`autonomous_data_loop`) and the threshold
calibrator (`calibrate_scaled_thresholds`) OPTIONALLY use a GROWN base
(produced by Part 1's `grown_base_builder`) instead of the bare scale base, so a
SECOND lego can be probed on top of a committed lego (depth-2 collection).

This is a NEW OPT-IN CODE PATH. It must NOT change the existing bare-base
behavior in ANY way. A running factory uses its in-memory code and is unaffected;
this only adds a capability that a FUTURE deliberate restart can opt into.

## Absolute constraints (violating any = reject)
1. Touch ONLY `experiments/growth_surrogate/2026-07-06-probe-discrimination/code/`.
   NO edits under `evolutionai/` or `scripts/`. (import-linter `experiments_forbidden`.)
2. **REGRESSION-FREE bare-base path.** The default (no grown base) behavior of
   `autonomous_data_loop` and `calibrate_scaled_thresholds` must be BYTE-IDENTICAL
   to today. The grown path is reached ONLY when an explicit grown-base checkpoint
   is supplied; when it is absent/None, every existing code path runs exactly as
   before. A restart of the CURRENT factory command (no new args) must behave
   identically to before this change.
3. No knob creep on the shipped default: prefer an OPTIONAL function parameter /
   env-free opt-in over a new required CLI flag. If a CLI opt-in is unavoidable it
   MUST default to the bare-base path and be documented as depth-2-only.
4. Reuse Part 1: `grown_base_builder.load_grown_base(grown_ckpt, spec)` returns
   `(grown_net, extra)` with `extra["val_stream"]`. Do NOT reimplement loading.
5. The grown base's threshold calibration is keyed to the GROWN checkpoint's sha
   (a grown base is a different base → its own calibration artifact, never the
   bare base's). Keep scale/path provenance correct.
6. ASCII only (naming gate), no banned tokens. GPU-free CPU tests (a factory is
   running on the GPU). Do NOT start/stop any process.

## Design (from spec-critic 20260728 — do NOT use a net-returning resolver)
The probe reloads the base from a ckpt PATH via bare `load_base`
(`phase1_gonogo.py:_evaluate` ~139/144), so a resolver that returns a net is
never consumed. The change point is the PROBE'S OWN LOAD CALL plus every
provenance site that derives a sha/path from the base ckpt. Use DEPENDENCY
INJECTION, single opt-in value flows everywhere:

- Add an OPTIONAL `base_loader_fn` (callable `(ckpt, spec, device) -> (net, extra)`)
  and/or an OPTIONAL `grown_ckpt` to `_evaluate` (`phase1_gonogo.py`). Default =
  today's bare `load_base` on the bare ckpt (UNCHANGED). When `grown_ckpt` is set,
  the probe loads via `grown_base_builder.load_grown_base` so the L+1 grown net is
  the thing docked-upon (a SECOND lego appends → base + committed + candidate).
- Thread a SINGLE grown `ckpt` + its `sha` from `run()` through EVERY site that
  currently derives them from the bare ckpt, so nothing self-rejects:
  * `run()` sha derivation (~857),
  * `_validate_threshold_provenance` (~639) — must accept the grown-sha-keyed thresholds,
  * `_setup_anchor_ctx` (~299/312) — anchors computed against the grown base + grown sha.
- `calibrate_scaled_thresholds.artifact_paths` (40-43) currently keys on
  `scale_path_id` ONLY → a grown calibration would OVERWRITE the bare artifact.
  Add the base-ckpt sha (or a grown suffix) to the artifact PATH so grown and bare
  calibrations are DISTINCT files; bare path/filename stays byte-identical when no
  grown base is used.

Everything above is reached ONLY when the grown opt-in is supplied. With it
absent/None, the sha, paths, loader, anchors, thresholds are byte-identical to today.

## Tests (CPU, GPU-free, `accept_grown_base_factory.py`)
1. **Regression (load-bearing):** `git diff` of the change is a PURE GUARDED
   ADDITION (no edit to any existing bare-path statement's behavior); AND the
   existing loop accept scripts (`accept_autonomous_loop.py` and any
   `accept_*` that drives `_evaluate`/`run`) still pass unchanged. Assert the
   bare `_evaluate`/anchor/threshold sha + artifact path are unchanged when no
   grown ckpt is given.
2. **End-to-end grown probe (NOT a resolver-in-isolation test):** build a grown
   base via Part 1 (scale_1 + 1 identity lego, `island_steps=0`), then DRIVE the
   REAL probe/loop seam with `grown_ckpt=...` for ONE candidate at a tiny tier and
   assert the docked-upon net had base+1 blocks and the probe appended the
   candidate to reach base+2 (depth-2 actually probed on the grown base).
3. **Provenance:** the grown calibration artifact PATH (not just its sha field)
   differs from the bare artifact path, so it cannot overwrite the bare file.
Print `ACCEPT: grown_base_factory GREEN`; skip cleanly if the scale_1 base ckpt
is absent.

## Definition of done
- `accept_grown_base_factory.py` GREEN on CPU (or clean skip), including the
  END-TO-END grown-probe assertion (test 2) — resolver-in-isolation is NOT enough.
- Regression (test 1) MUST pass: bare path byte-identical, existing accept scripts
  still green — the load-bearing guarantee the running factory is unaffected.
- `scripts/check_naming.py` green; `ruff` clean; import-linter `experiments_forbidden` green.
- Report lists EXACTLY which existing lines changed in `phase1_gonogo.py`,
  `autonomous_data_loop.py`, `calibrate_scaled_thresholds.py`, and proves each is a
  guarded addition that leaves the no-grown-base path behaviorally unchanged.
