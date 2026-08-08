# Gate-Dose Pilot Protocol

## Purpose

Measure whether a larger initial LayerScale gate reveals useful Lego
compatibility and recovery signals that the current `1e-4` learnable gate hides.
This is an isolated discovery experiment. It is not a production growth policy
and its rows are never appended to the main campaign dataset.

## Fixed design

- Scale: `scale_1`.
- Candidate count: `12`.
- Candidate membership: stable SHA-256 draw from the generator output using the
  pilot seed, written to the manifest before probing.
- Policies: `current` (leave the docked `1e-4` gate unchanged), `gate_0p10`, and
  `gate_0p20`.
- Gate remains learnable in every arm. Only the initial scalar differs.
- Primary horizons: `N50` and `N400`, with the same candidates in every arm.
- Same base checkpoint, CRN seed, batch geometry, optimizer, base freeze path,
  and anchor suite in every arm.
- The existing `LayerScaleDockIntegration` path is reused. The forced
  `MaskRampIntegration` path is not part of this pilot.

## Stop and logging rules

- NaN, Inf, OOM, construct failure, or identity failure is a hard-stop label.
- A finite loss shock is logged and the candidate continues to the requested
  horizon. Existing production thresholds do not reject a pilot arm.
- Raw loss, gate, gradient, optimizer, cost, output-contribution, and anchor
  telemetry are persisted for every completed cell.
- A pilot cell is keyed by `(policy_id, candidate_id, N)` and can resume without
  duplicating a completed row.

## Primary observations

- N400 loss improvement and rank ordering.
- Dock-time loss shock and recovery trajectory.
- Hidden-output contribution at gate `0`, the live gate, and gate `1`.
- Gate movement, island gradient vitality, optimizer movement, anchor retention,
  step time, and peak memory.

## Interpretation limits

This pilot is a go/no-go diagnostic, not a powered claim about the full random
Lego population. A positive result authorizes a larger preregistered campaign;
a null or unstable result keeps production unchanged. Pilot rows must remain
separate from the current-policy predictor training set and carry their policy
identifier in every analysis.

## N1000 extension

The completed primary pilot can be extended without rerunning N50/N400 by
passing `--horizons 1000`. The extension:

- uses the same 12 candidate ids and seed from the parent manifest;
- refuses to run if the parent pilot is incomplete;
- reuses and SHA-checks the exact parent base checkpoint;
- writes a separate `*_n1000_extension/` directory and never rewrites the
  primary observations;
- measures the same three policies at N1000 only.

This extension is the long-horizon test for whether the N50 shock and N400
recovery continue, reverse, or settle. Its rows must be analysed as a separate
extension before any production policy decision.
