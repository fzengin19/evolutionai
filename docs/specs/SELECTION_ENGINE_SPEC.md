# Selection Engine Spec (Faz 5)

**Status:** frozen 2026-05-11.
**Source of truth:** `MIND_V2_MASTER_PLAN.md §7` (axiom) + this spec (formula).
**Implementation:** `mind/evolution/*.py`; numeric defaults in `mind/config.py::SelectionConfig`.

This document fixes the algorithmic detail that the master plan keeps abstract.
Every number here was chosen from EvolutionAI's own profile — **FP16 / 8 GB /
~4.2 M params V0 / 2 buckets / atom-swap-only mutations**. Where prior
projects' lessons are useful, they appear as a *principle* (e.g. "multi-metric
beats single-metric"), never as a verbatim formula. Tune from `arena_log`
analysis — don't carry numbers across projects.

---

## 1. Why a selection engine at all?

The mutation pool is open by design: any axis option that exists in code is
sampleable. Without a filter the search collapses into noise. The selection
engine is the **only** gatekeeper — it must do three jobs:

1. **Reject the catastrophically broken** (NaN, OOM, gradient explosion) — cheap.
2. **Reject the locally-good-globally-bad** (improves overall loss but kills
   one bucket; or wins one metric but loses five).
3. **Distinguish signal from probe noise** (the loss curve on a 4-min probe is
   inherently noisy; we need statistical confidence, not single-shot wins).

Hard veto solves #1. Composite z-score + Pareto solve #2. Bootstrap CI solves
#3 (gated off in V0 — see §4.3).

## 2. Probe shape

| Knob                    | V0 default | Reasoning                                                                 |
|-------------------------|-----------:|---------------------------------------------------------------------------|
| `probe_steps`           |        300 | b=64, s=256 → ~5M tok per probe. 5 cand → ~25M tok. ~4 min on RX 6650 XT. |
| `probe_eval_count`      |          5 | One eval every 60 steps. Gives 5 measurements per candidate.              |
| `eval_tail_window`      |          3 | First 2 evals discarded as transient — and MSG mask completes at 0.6×probe, so the last 3 are guaranteed post-ramp. |
| `candidates_per_tournament` | 5      | K=5 keeps probe overhead ~25% of a 100-step training breath.              |

The MSG ramp (0→1 over 0.6×probe) is the *reason* the tail window is 3, not a
parameter to be tuned in isolation: if you change `probe_steps`, the mask
completes at the same fraction, so 3-of-5 stays valid.

## 3. Hard veto (cheapest first)

### 3.1 Probe-time (probe is aborted mid-flight)
| #  | Reason          | Trigger                                                |
|----|-----------------|--------------------------------------------------------|
| V1 | `nan_or_inf`    | train_loss / grad_norm is NaN or Inf any step          |
| V2 | `oom`           | CUDA OOM (caught + recorded)                           |
| V3 | `grad_explode`  | `grad_norm_p99 > grad_explode_factor × no_op_p99`      |

### 3.2 Post-probe (before composite is computed)
| #  | Reason          | Trigger                                                                  |
|----|-----------------|--------------------------------------------------------------------------|
| V4 | `regression`    | `mean(bucket_val_loss) > pre_event_val_loss`                              |
| V5 | `bucket_worst`  | `max(per-bucket Δ) > bucket_worst_threshold_nat`                          |
| V6 | `train_val_gap` | `train_val_gap > train_val_gap_factor × no_op_gap`                        |

Defaults: `grad_explode_factor=5`, `bucket_worst_threshold_nat=0.05 nat`,
`train_val_gap_factor=2`. The first is a universal "obviously broken" signal.
The latter two are the looseness V0 needs — 2 buckets means high natural
variance, so over-strict thresholds starve the engine.

## 4. The six composite metrics

All metrics are **higher-is-better** post-normalization. Lower-is-better
quantities (losses, variances, std) are negated before z-scoring. Z-score is
across the K candidates of the current tournament (no cross-tournament leak).

```python
raw[i] = {
    "loss_mean":   -mean(bucket_val_loss[i]),     # overall quality
    "loss_worst":  -max(bucket_val_loss[i]),      # worst-bucket protection
    "loss_var":    -var(loss_eval_pts[i][-3:]),   # learning-curve stability
    "grad_stable": -std(grad_norm_history[i]),    # grad-noise penalty
    "ppg":         -val_loss_delta[i] / max(param_delta_M[i], 1e-3),
    "ppt":         -val_loss_delta[i] / max(probe_wall_clock_sec[i], 1e-3),
}
```

`val_loss_delta = mean(bucket_val_loss) - pre_event_val_loss` — negative when
the candidate improves; the leading `-` flips it to higher-is-better.

### 4.1 V0 weights

| Metric        | V0 weight | Rationale                                                                  |
|---------------|----------:|----------------------------------------------------------------------------|
| `loss_mean`   |      0.35 | Single most diagnostic signal.                                              |
| `loss_worst`  |      0.25 | Pareto-style guard against any-bucket regression.                           |
| `loss_var`    |      0.15 | Stable curves generalize better than noisy ones.                            |
| `grad_stable` |      0.10 | Noisy grads predict unstable training.                                      |
| `ppg`         |      0.00 | **Atom-swap → Δparams=0 → ppg is structural noise.** Re-enable in Faz 12.   |
| `ppt`         |      0.15 | 8 GB GPU + ~4 min budget per tournament — wall-clock cost is real.          |

Split: 75% quality + 25% cost. Quality dominates because committing a
fast-but-bad mutation is harder to undo than rejecting a slow-but-good one.

Note `ppg=0`: V0's only mutation class (atom-swap) has zero parameter delta,
so `val_loss_delta / param_floor` is the same constant for every candidate
and adds no information. The metric is computed and logged anyway — we'll
turn its weight up the day macro-width lands.

### 4.2 Composite

```python
composite[i] = sum(w * zscore(raw_metric_across_candidates)[i] for metric, w in weights)
```

### 4.3 Margin + Pareto + CI (winner gates)

1. **Significance margin**:
   `sig_margin = max(sig_margin_floor, 0.5 * std(composite))`
   Winner must clear `composite[no_op] + sig_margin`. Default floor 0.5.
2. **Pareto stability**:
   Winner must beat `no_op` on `pareto_min_wins` of the 6 raw metrics. Default 4.
3. **Bootstrap CI overlap**:
   In V0 the gate is **OFF** (`use_bootstrap_ci_gate=False`). With only 2
   buckets the resampled-mean CIs are wide enough that the gate rarely fires
   — it costs a real win to a noise-driven false negative. CI is still computed
   and logged so Faz 8 (5 buckets) can flip the gate on without re-running V0.

If no candidate passes the gates → `STEADY` (no commit, no harm done).

## 5. Anti-stagnation

- **Streak penalty.** If `<axis>.<new_option>` (family key — layer-agnostic) has
  won `streak_threshold=3` tournaments in a row, the next tournament subtracts
  `streak_penalty=0.5` from that family's composite (in z-score units; ~0.5σ).
  A penalty is *not* a pool ban; the candidate can still win if its delta is
  big enough.
- **Exploration bonus.** Every `bonus_every=10` tournaments, the least-tried
  family gets `+explore_bonus=0.3` added to its composite. Cold-start safe:
  ties broken by alphabetic family name.

These are score-level pressures, never gates. They prevent the engine from
locking into one axis swap but don't override a genuinely better candidate.

## 6. Sampling (1 + 2 + 1 + 1)

K=5 per tournament:

| # | Role            | Source                                                                    |
|---|-----------------|----------------------------------------------------------------------------|
| 1 | `no_op`         | mandatory baseline; same probe, same RNG, no `apply_atom_swap`             |
| 2 | exploit         | top-2 distinct winners from the last 5 tournaments (arena_log lookup)     |
| 1 | smart_explore   | a near-miss family (beat no_op but didn't win) from the last 3 tournaments; falls back to UCB-style least-tried family if no near-miss exists |
| 1 | uniform         | random pick from `enumerate_actions(model)`                                |

Cold-start: with empty history, exploit + smart_explore both fall through to
uniform — the first few tournaments are effectively pure exploration.

## 7. Snapshot + restore

A tournament is a controlled experiment: every candidate starts from the
*same* model, optimizer, RNG, and scaler state.

```python
@dataclass
class TournamentSnapshot:
    block_states: list[dict]        # state_dict of every Block (pre-MaskedBlock)
    embed_state: dict
    final_norm_state: dict
    optim_state: dict               # AdamW moment estimates etc.
    scaler_state: dict              # GradScaler scale + growth tracker
    rng_torch: bytes                # torch.get_rng_state()
    rng_numpy: dict
    pre_event_val_loss: float
    pre_event_bucket_loss: dict[str, float]
    no_op_grad_norm_p99: float
    no_op_train_val_gap: float
```

**Topology restore.** `apply_atom_swap` wraps a `Block` in a `MaskedBlock` —
that's a structural change `state_dict.load` can't undo. Restore order is:

```python
def restore(model, optim, scaler, snapshot):
    for i, blk in enumerate(model.blocks):       # unwrap topology FIRST
        if isinstance(blk, MaskedBlock):
            model.blocks[i] = blk.base
    for i, sd in enumerate(snapshot.block_states):
        model.blocks[i].load_state_dict(sd)
    model.tok_embed.load_state_dict(snapshot.embed_state)
    model.final_norm.load_state_dict(snapshot.final_norm_state)
    optim.load_state_dict(snapshot.optim_state)
    scaler.load_state_dict(snapshot.scaler_state)
    torch.set_rng_state(torch.ByteTensor(list(snapshot.rng_torch)))
    np_random.set_state(snapshot.rng_numpy)
```

Round-trip must be byte-exact when no candidate is committed — verified by
unit test.

## 8. Arena log (JSONL)

Path: `checkpoints/runs/<run_name>/arena_log.jsonl`. One record per candidate
per tournament. Fields match `TournamentVerdict` plus probe metadata:

```json
{
  "tournament_id": 0,
  "candidate_idx": 0,
  "action": "0.attention.softmax_to_relu2" | null,
  "slot_role": "no_op" | "exploit" | "smart_explore" | "uniform",
  "veto_reason": "nan_or_inf" | "regression" | ... | null,
  "bucket_val_loss": {"tr_dev": 5.12, "en_dev": 4.98},
  "loss_eval_pts": [9.1, 8.4, 7.7, 7.1, 6.8],
  "grad_norm_history": [/* per-step */],
  "param_delta_M": 0.0,
  "probe_wall_clock_sec": 47.3,
  "composite_score": 0.41,
  "metric_z_scores": {"loss_mean": 1.2, ...},
  "pareto_wins_vs_no_op": 4,
  "diversity_penalty": 0.0,
  "diversity_bonus": 0.0,
  "bootstrap_ci": [4.95, 5.18],
  "ci_overlaps_no_op": true,
  "is_winner": true
}
```

The log is append-only, monotonic, and never trimmed. Offline analysis (later
phases) re-derives composite weights from this corpus.

## 8.1 Evolution tree visualization (Bundle 2 UI)

The arena_log is read by the web UI as **one growing evolution tree**, not as
per-tournament trees. Structure:

- **Root**: V0 (the genesis cell).
- **Each tournament** is a fan of K branches off the *current trunk vertex*
  (= the last COMMITted generation).
  - On **COMMIT**: 1 winning branch becomes the next trunk segment, growing
    a new vertex Vn+1. The other K-1 branches are visible stubs.
  - On **STEADY**: all K branches are stubs; trunk vertex doesn't advance.
- **Active tournament**: branches show a CSS pulse animation while probes are
  running. Scores stream in as candidates complete.
- **Hovering a branch** shows: composite score, per-bucket val_loss, veto
  reason (if any), z-score breakdown, wall-clock seconds.

The tree always shows the *complete* evolution history — never per-tournament
splits. The user can scroll back to V0 to see lineage end-to-end.

## 9. Test coverage targets

| Module                                 | Unit tests | Notes                                          |
|----------------------------------------|------------|------------------------------------------------|
| `tournament.py` (stats helpers)        | ≥ 30       | Pure numpy, no GPU                              |
| `arena_log.py`                         | ≥ 5        | JSONL round-trip                                |
| `adaptive_k.py` + `throughput.py`      | ≥ 10       | Pure logic                                      |
| `sampling.py`                          | ≥ 8        | Deterministic seed                              |
| `snapshot.py`                          | ≥ 6        | Byte-exact round-trip with + without atom-swap  |
| `tournament.py::run_tournament` (int)  | ≥ 2        | Tiny model + probe_steps=4 end-to-end           |
| **Total**                              | **≥ 60**   |                                                |
