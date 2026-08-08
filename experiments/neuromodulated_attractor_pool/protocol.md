# Protocol: Neuromodulated Attractor Pool V12 Comparison

## 1. Goal

V11 showed that fixed Direct Feedback Alignment (DFA), eligibility traces, and
row normalization collapse on an 8-state autonomous recurrent cycle. V12 tests
whether any of three proposed rescue directions produces a stronger result:

1. corrected synaptic scaling for the original DFA trace arm,
2. local predictive-state delta learning,
3. zeroth-order evolutionary search,
4. biology-inspired E/I constraints plus short-term depression on top of
   evolutionary search.

The goal is not to prove a production-ready architecture. The goal is to decide
which research branch, if any, remains alive after the strict stress test.

---

## 2. Shared Stress Test

- State sequence: `A -> B -> C -> D -> E -> F -> G -> H -> A`.
- Symbol dimension: 8.
- Pool dimension: 48.
- Training horizon: 64 local steps.
- Test horizon: 200 free-running steps.
- Test input: noisy `A` only at step 0, then all external inputs are zero.
- Output readout: first 8 hidden coordinates.
- No argmax, no thresholding, no backpropagation.
- Failure threshold: post-locking MSE > 0.15.
- Seeds: 0, 1, 2.

---

## 3. Arms

### A. `dfa_trace_row_cap`

Fixed DFA plus eligibility traces. The V11 scaling bug is corrected: row norms
are now capped only when they exceed the cap. Small rows are not inflated.

### B. `predictive_delta`

A local predictive-coding-like delta rule. Each recurrent step receives a target
internal state code for the next symbol and updates `W` with a local prediction
error. This removes fixed random feedback from the recurrent credit path.

### C. `evolution_strategy`

A zeroth-order population search over `W` and `U`. It keeps mutations that reduce
the rollout objective and uses normalized population rewards as an evolution
strategy update. This arm uses no local plasticity and no gradient backprop.

### D. `bio_ei_depression_es`

The evolutionary arm plus two biology-inspired constraints:

- Dale-style fixed column signs: 80% excitatory, 20% inhibitory.
- Short-term presynaptic depression during recurrent rollout.

These constraints target the V11 saturation and collinearity failure modes.

---

## 4. Acceptance Criteria

An arm is eligible for follow-up only if it passes all conditions:

1. mean failure rate below 10% across seeds,
2. no seed with more than 25% failures,
3. mean test error below 0.12,
4. final activations do not collapse to a flat saturated state.

Passing this protocol does not promote an arm into the main architecture. It only
authorizes a larger, batched, multi-seed follow-up.
