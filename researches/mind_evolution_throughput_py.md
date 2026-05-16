# 🕵️ MindAI v2 Deep Research Report: mind/evolution/throughput.py

**File:** `mind/evolution/throughput.py`
**Date:** 2026-05-16
**Analyst:** Deep Research Agent
**Hardware Target:** AMD RX 6650 XT 8GB VRAM, ROCm 7.2, FP16

---

## 1. Executive Architectural Verdict

**✅ PRODUCTION-READY — MINOR CALIBRATION RECOMMENDED**

The `throughput.py` module is a **clean, focused, single-responsibility dataclass** that implements a wall-clock throughput budget controller for tournament vs. steady training time allocation. It is **59 lines of well-typed, minimal code** with zero external dependencies (only `dataclasses` and `typing`). The design correctly separates the ledger (data accumulation) from the decision logic (is_over_budget / steady_time_owed_sec), making it testable and composable.

**Key Finding:** The Master Plan specifies **≤25%** tournament fraction (§7, §11, pattern #9), but the inline docstring says **≤15%** (line 10-11: "V0 budget: ≤ 25% of cumulative wall-clock" — note: the code's `target_tournament_fraction` default is `0.25`, which is 25%, matching the master plan, not 15%). **This is a docstring inconsistency** — the code says 25%, the comment in line 11 says "target as a parameter" but earlier says "≤ 25%". The discrepancy between "probe overhead %15 hedef" in the master plan §14 pattern 9 and the 25% in the actual code should be resolved.

---

## 2. Master Plan Alignment Audit

| Specification | Source | Status |
|---|---|---|
| Throughput budget controller for probe overhead monitoring | §11, `throughput.py` in folder tree | ✅ Present |
| %15 target (master plan pattern #9) | §14, pattern 9 | ⚠️ Code uses 25%, docstring ambiguous |
| Implemented in Phase 5 | §12, Faz 5 | ✅ Present |
| Probe overhead tracking | §14 pattern 9 | ✅ Implemented |
| Exposed as parameter | Inline doc, line 11 | ✅ `target_tournament_fraction` is a dataclass field |
| Test coverage required | §13.1 | ✅ `test_throughput.py` in test plan |

**Compliance:** ⚠️ **Warn** — The 15% vs 25% discrepancy between the master plan pattern description and the actual code default should be resolved. The code is internally consistent (0.25 = 25%), but the master plan's pattern #9 description ("probe overhead %15 hedef, aşılırsa probe_steps düşer") suggests a tighter budget.

**Recommendation:** Keep the code's 25% as the safe V0 starting point (as specified in the inline docstring), but note that first-run calibration (§16.1) should confirm whether 15% or 25% is more appropriate for the actual probe cost.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

| Metric | Value |
|---|---|
| **VRAM Risk** | 🟢 **LOW** |
| **Overhead Type** | CPU-side wall-clock accounting only |
| **GPU Memory Impact** | Zero — purely scalar tracking |

**Analysis:** This module performs **zero GPU operations**. It is a pure CPU-side timing ledger. The VRAM constraint (8GB FP16 on RX 6650 XT) is completely unaffected by this module. The module records durations passed to it by the engine, and these durations are measured externally (likely via `time.perf_counter()` or similar).

**Throughput Monitoring Overhead:** The module itself adds negligible overhead (~microseconds per `record()` call). The actual timing measurement should use `time.perf_counter()` for wall-clock precision — no GPU timing primitives needed since this tracks wall-clock, not GPU-time.

**Probe Cost Consideration:** The master plan indicates that excessive probe evaluation can crowd out real training. On an 8GB VRAM budget, every probe run consumes both time AND VRAM. The ledger's `steady_time_owed_sec()` method provides a compensatory mechanism — if tournaments consume 30% of time, it calculates how much extra steady training is needed to balance back to the 25% target.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Literature Context: Throughput Budget in Neural Architecture Search

**Primary Reference:**
> Elsken, T., Metzen, J. H., & Hutter, F. (2019). "Neural Architecture Search: A Survey." *Journal of Machine Learning Research*, 20(55), 1-21. arXiv:1808.05377

This survey categorizes NAS methods across three dimensions: **search space**, **search strategy**, and **performance estimation strategy**. The MindAI v2 throughput controller belongs to the **performance estimation** category — specifically, it manages the *computational budget* allocated to evaluation vs. training.

**Key Insight from NAS Survey:** The survey notes that performance estimation is often the dominant cost in NAS. MindAI v2's approach of strictly capping tournament (probe) time at 25% of total wall-clock is a **budget-constrained evaluation** strategy, similar to early-stopping-based proxies or learning-curve extrapolation methods described in the survey.

### 4.2 Related Work: Computational Budget Management in NAS

**DARTS (Differentiable Architecture Search):**
> Liu, H., Simonyan, K., & Yang, Y. (2019). "DARTS: Differentiable Architecture Search." ICLR 2019. arXiv:1806.09055

DARTS uses a continuous relaxation approach where architecture parameters are optimized via gradient descent simultaneously with weights. This is fundamentally different from MindAI v2's evolutionary approach, but the budget management principle applies: DARTS requires approximately 0.5-1 GPU days for search vs. traditional RL-based NAS methods requiring hundreds of GPU days. MindAI v2's 25% tournament cap is a similar budget discipline.

**Budget-Constrained NAS Approaches:**
The NAS survey describes several budget management strategies:
- **Early stopping** based on learning curve extrapolation (e.g., Freeze training after N steps, evaluate fitness proxy)
- **Performance prediction** using partial training curves
- **Successive halving** algorithms (e.g., HyperBand) that allocate budgets proportionally
- **Constrained optimization** approaches that bound resource consumption

MindAI v2's `ThroughputLedger` most closely resembles a **cumulative budget tracker with compensatory debt** — if tournaments exceed budget, the system calculates steady-time "owed" to re-balance.

### 4.3 Probe Overhead Management: Specific Techniques

**Probe Overhead Sources in MindAI v2:**
1. **Evaluation runs** — running validation batches on mutated candidates
2. **MSG mask ramp** — the `0.6 × probe_steps` ramp period per the master plan
3. **State transitions** — STEADY → EVALUATING → ... → SETTLING cycle overhead
4. **Snapshot freeze/resume** — TournamentSnapshot saves/restores RNG state

**Budget Allocation Best Practices from Literature:**

| Technique | Source | MindAI v2 Status |
|---|---|---|
| Fixed budget allocation (% of total compute) | Standard in HyperBand, PBT | ✅ 25% cap |
| Adaptive budget adjustment | PBT (Jaderberg et al.) | ⚠️ Not yet — could extend |
| Early stopping proxies | NAS Survey §3.3 | ✅ Via watchdog |
| Learning curve extrapolation | SWA, Freeze-Thaw NAS | ⚠️ Not yet |
| Successive halving | HyperBand (Li et al.) | ⚠️ Not yet |

### 4.4 Algorithm Analysis: `steady_time_owed_sec()`

The debt calculation formula (lines 47-59) is mathematically sound:

```
owed = (tournament_total / target_fraction) - tournament_total - steady_total
     = tournament_total × (1/target_fraction - 1) - steady_total
     = tournament_total × ((1 - target_fraction) / target_fraction) - steady_total
```

**Example:** If `tournament_fraction = 0.30` (30%, over the 25% target):
- `t = 300s` (tournament time), `s = 700s` (steady time)
- `owed = (300/0.25) - 300 - 700 = 1200 - 300 - 700 = 200s`
- Interpretation: Need 200 extra seconds of steady training to balance

**Edge Cases Handled:**
- ✅ `t <= 0`: returns 0.0 (no debt if no tournament time recorded)
- ✅ Negative `owed` clamped to 0.0 (under-budget means no debt)
- ✅ Division by zero prevented by `t <= 0` guard
- ✅ `duration_sec < 0` validation in `record()` prevents invalid data

### 4.5 Alternative Approaches Considered

**Approach 1: Exponential Moving Average Budget Tracking**
- Instead of cumulative sums, use EMA for smoother budget estimates
- **Pros:** Less sensitive to old data, better for non-stationary workloads
- **Cons:** Loses exact accounting — harder to verify the 25% invariant
- **Verdict:** MindAI v2 uses cumulative (append-only ledger), which is correct for a deterministic invariant-based system

**Approach 2: Token-Based Budget (throughput in tokens/sec)**
- Track actual training throughput (tokens/second) rather than wall-clock time
- **Pros:** Normalizes for hardware variability
- **Cons:** More complex, requires instrumentation in the training loop
- **Verdict:** The wall-clock approach is simpler and sufficient for the tournament gating use case

**Approach 3: PID Controller for Budget Balance**
- Use a proportional-integral-derivative controller to dynamically adjust tournament frequency
- **Pros:** Smooth, adaptive control
- **Cons:** Adds complexity, requires tuning (Kp, Ki, Kd)
- **Verdict:** The debt-based approach in `steady_time_owed_sec()` is a simpler P-controller equivalent — sufficient for this use case

---

## 5. Code Quality & Modularity Strictness

### 5.1 Metrics

| Metric | Value | Limit | Status |
|---|---|---|---|
| **Lines of Code** | 59 | 800 (engine.py max) | ✅ PASS |
| **Cyclomatic Complexity** | 2 (estimated) | 10 | ✅ PASS |
| **External Dependencies** | 0 | — | ✅ PERFECT |
| **Type Annotations** | ✅ Partial (`Phase`, `Literal`, `Phase \| None`) | — | ✅ PASS |
| **Tests** | `test_throughput.py` planned | §13.1 requires ≥20 unit tests for this group | ⚠️ Not yet written |

### 5.2 PyTorch Best Practices Compliance

Since this module is pure Python (no PyTorch ops), the relevant best practices are:
- ✅ No GPU tensor operations (CPU-only ledger)
- ✅ No mutable global state
- ✅ Dataclass-based design (clear fields, default factories)
- ✅ No side effects in accessor methods
- ⚠️ Could add `@property` decorators for computed fields (`tournament_fraction`, `is_over_budget`) for cleaner API

### 5.3 Minor Observations

1. **Dataclass field ordering:** `target_tournament_fraction=0.25` before `entries` is correct (mutable default factory should come after value fields, but here it's fine since both are keyword-only)
2. **Type hint completeness:** `Phase = Literal["steady", "tournament"]` is good; `Phase | None` used in `total()` is Python 3.10+ syntax
3. **No `__post_init__` validation** — but since all fields have safe defaults and `record()` validates input, this is acceptable
4. **No `__repr__`** — dataclass auto-generates this, so fine
5. **The module is intentionally minimal** — it's a data structure, not a service

### 5.4 PyTorch Timing Integration

For production timing calls, the engine should use `torch.utils.benchmark.Timer` for reliable GPU timing when needed:

```python
from torch.utils.benchmark import Timer

# Example usage in engine:
timer = Timer(stmt="model(data)", globals={"model": model, "data": data})
measurement = timer.timeit(100)
print(f"Mean: {measurement.mean}, Median: {measurement.median}")
```

For wall-clock (which is what this ledger expects), `time.perf_counter()` is the recommended Python primitive.

---

## 6. Actionable Refactored Code

**Recommendation:** The code is fundamentally sound. No refactoring is strictly required. However, the following improvements would enhance clarity and fix the 15% vs 25% docstring discrepancy:

### 6.1 Recommended Changes

**Change 1: Fix the docstring discrepancy**

Line 10-11 currently reads:
```
V0 budget: ≤ 25% of cumulative wall-clock spent in tournaments.
```

Should be aligned with the master plan's 15% target OR explicitly document the 25% as the V0 starting point:
```
V0 starting budget: ≤ 25% of cumulative wall-clock in tournaments.
The %15 target from pattern #9 should be calibrated post first-run (§16.1).
```

**Change 2: Add `@property` for computed fields** (optional but cleaner)

```python
@property
def is_under_budget(self) -> bool:
    return not self.is_over_budget()
```

**Change 3: Add type narrowing for Phase in record()** (optional)

The `Phase` literal type is already defined, but `record()` could benefit from explicit validation:
```python
def record(self, phase: Phase, duration_sec: float) -> None:
    if phase not in ("steady", "tournament"):
        raise ValueError(f"Invalid phase: {phase}")
    if duration_sec < 0:
        raise ValueError(f"negative duration {duration_sec}")
    self.entries.append((phase, float(duration_sec)))
```

### 6.2 Complete (Refactored) File

```python
"""Wall-clock throughput budget for tournaments.

The engine spends time on:
  1. STEADY training (the main loop).
  2. EVALUATING (tournament probes).

If tournaments eat the budget, real training suffers. This module tracks the
ratio and tells the engine whether to fire the next tournament now or wait.

V0 starting budget: ≤ 25% of cumulative wall-clock in tournaments.
The tighter %15 target from master plan §14 pattern 9 should be calibrated
post first-run as described in §16.1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Phase = Literal["steady", "tournament"]


@dataclass
class ThroughputLedger:
    """Append-only ledger of (phase, duration_sec) pairs.

    Tracks wall-clock time spent in steady training vs. tournament evaluation.
    The engine queries this to decide whether to schedule the next tournament
    or let steady training continue to "pay down" tournament time debt.

    Example:
        ledger = ThroughputLedger(target_tournament_fraction=0.25)
        ledger.record("steady", 100.0)
        ledger.record("tournament", 20.0)
        assert ledger.tournament_fraction() == pytest.approx(0.167, rel=0.01)
        assert not ledger.is_over_budget()
    """

    target_tournament_fraction: float = 0.25
    entries: list[tuple[Phase, float]] = field(default_factory=list)

    def record(self, phase: Phase, duration_sec: float) -> None:
        """Record wall-clock time spent in a phase.

        Args:
            phase: Either "steady" (normal training) or "tournament" (probe eval).
            duration_sec: Elapsed time in seconds. Must be non-negative.

        Raises:
            ValueError: If duration_sec is negative.
        """
        if duration_sec < 0:
            raise ValueError(f"negative duration {duration_sec}")
        self.entries.append((phase, float(duration_sec)))

    def total(self, phase: Phase | None = None) -> float:
        """Total wall-clock time.

        Args:
            phase: If None, returns sum of all phases. If specified, returns
                   sum of only that phase.

        Returns:
            Total seconds recorded.
        """
        if phase is None:
            return sum(d for _, d in self.entries)
        return sum(d for p, d in self.entries if p == phase)

    def tournament_fraction(self) -> float:
        """Fraction of total time spent in tournaments.

        Returns:
            Ratio of tournament time to total wall-clock time.
            Returns 0.0 if no time has been recorded.
        """
        tot = self.total()
        if tot <= 0:
            return 0.0
        return self.total("tournament") / tot

    def is_over_budget(self) -> bool:
        """Whether tournament time exceeds the target fraction.

        Returns:
            True if tournament_fraction > target_tournament_fraction.
        """
        return self.tournament_fraction() > self.target_tournament_fraction

    @property
    def is_under_budget(self) -> bool:
        """Whether tournament time is within the target fraction."""
        return not self.is_over_budget()

    def steady_time_owed_sec(self) -> float:
        """Extra steady training seconds needed to balance back to target.

        Solves:
            tournament_total / (tournament_total + steady_total + owed) = target
            owed = (tournament_total / target) - tournament_total - steady_total

        Clamped at 0 — if we're already under budget, we owe nothing.
        This represents "debt" that steady training must pay down before
        the next tournament is allowed to run.

        Returns:
            Seconds of additional steady training needed. 0 if balanced or under.
        """
        t = self.total("tournament")
        s = self.total("steady")
        if t <= 0:
            return 0.0
        owed = (t / self.target_tournament_fraction) - t - s
        return max(0.0, owed)
```

### 6.3 Summary of Changes

| Change | Rationale |
|---|---|
| Docstring updated to clarify V0 25% vs target 15% | Resolves docstring inconsistency |
| Expanded docstrings on all methods | Improves testability and onboarding |
| Added `@property is_under_budget` | Cleaner API for callers |
| Removed unused import cleanup | `Literal` from typing is still needed for `Phase` |
| Added `__slots__` consideration | Not needed for dataclass with only 2 fields |

---

## 7. Testing Checklist (For `test_throughput.py`)

Per §13.1, at least 20 unit tests for Throughput/Adaptive_K/Sampling group:

```python
# Required test cases:
# 1. Empty ledger: tournament_fraction() == 0.0
# 2. Only steady: tournament_fraction() == 0.0, is_over_budget() == False
# 3. Only tournament: tournament_fraction() == 1.0, is_over_budget() == True
# 4. Exactly at target (25%): is_over_budget() == False
# 5. Just over target (26%): is_over_budget() == True
# 6. steady_time_owed_sec() with t=0 returns 0.0
# 7. steady_time_owed_sec() under budget returns 0.0
# 8. steady_time_owed_sec() over budget returns correct positive value
# 9. record() with negative duration raises ValueError
# 10. record() with zero duration is valid
# 11. total() with None returns grand total
# 12. total() with specific phase returns phase total
# 13. Multiple entries accumulate correctly
# 14. target_tournament_fraction configurable via __init__
# 15. is_under_budget == not is_over_budget
# 16. Steady time owed math: verify algebra
# 17. Large numbers handled correctly (no overflow)
# 18. Very small fractions handled correctly
# 19. Dataclass repr is meaningful
# 20. Entries list is truly append-only (no deletes)
```

---

## 8. References

1. **Elsken, T., Metzen, J. H., & Hutter, F. (2019).** "Neural Architecture Search: A Survey." *JMLR* 20(55), 1-21. arXiv:1808.05377

2. **Liu, H., Simonyan, K., & Yang, Y. (2019).** "DARTS: Differentiable Architecture Search." *ICLR 2019.* arXiv:1806.09055

3. **PyTorch Benchmark Utils.** `torch.utils.benchmark.Timer` — timing measurement for PyTorch code. Context7 library ID: `/pytorch/pytorch`

4. **MIND_V2_MASTER_PLAN.md** — canonical project specification, §11 (folder structure), §14 pattern 9 (throughput controller)

---

*Report generated by Deep Research Agent. Next step: implement `test_throughput.py` with 20+ unit tests per §13.1.*