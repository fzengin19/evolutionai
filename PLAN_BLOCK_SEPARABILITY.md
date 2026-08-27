# Are block effects separable? — the experiment that decides whether the
# data factory is necessary

Written 2026-08-28.

The scale-1 data factory (`PLAN_SCALE1_DATA_FACTORY.md`) exists to learn a
statistical surrogate: given a randomly generated lego, predict what it will
do. That surrogate is needed for exactly one reason — **a lego is an opaque
mixture whose effect cannot be read off its composition.**

This plan tests whether that reason holds.

If a lego is a **pure single class**, and if the effect of adding one decomposes
into a class term, a position term and a context term with a small remainder,
then there is nothing left for a surrogate to predict. The growth decision
becomes a lookup in a small table that a few GPU-days of measurement can fill,
and months of collection buy nothing that the table does not already say.

Either answer is worth having. If separability holds, the factory is retired
and the months are saved. If it fails, the size of the failure is the **first
honest measurement of why the factory is needed** — today that necessity is an
assumption, not a number.

This line does not cancel, pause, or delete anything in the data factory. It
asks whether the factory is necessary, and it must be able to answer "yes".

---

## 1. The claim, stated so it can fail

Write `E(C, p, B)` for the measured effect of docking a pure lego of class `C`
at position `p` into base `B`.

**H-SEP (separability).**

    E(C, p, B) ≈ f(C) + g(p) + h(B) + ε

with `ε` small relative to the spread of `f` across classes.

H-SEP is a conjunction of four claims, each of which can be false on its own,
and each of which is tested separately below:

| | claim | fails if |
|---|---|---|
| **Q1** | the classes are real — each has a capability signature no other class has | the block library does not cluster into the hypothesised classes |
| **Q2** | the isolated signature transfers — it predicts *which* capability moves when the block is docked in a live chain | a block that tracks state on a synthetic task does not improve state-like behaviour in the real model |
| **Q3** | effects add — `E(A then B) ≈ E(A) + E(B)` | the residual is the same order as the class spread |
| **Q4** | position is a separate, small term — not entangled with class | the best class at depth 3 differs from the best class at depth 12 by more than the class spread itself |

**H-SEP is rejected if any of Q1–Q4 fails.** It is not rescued by fitting a
correction term after seeing the data; that is what the surrogate already is.

### The three hypothesised classes

The trichotomy is not invented here. It is the decomposition the strongest
published hybrid already uses — NVIDIA's 8B Mamba-2-Hybrid is 4 attention +
28 MLP + 24 Mamba-2 layers, and Nemotron-H holds attention at roughly 8% of
layers across scales. Naming the three classes is naming what that hybrid is
made of:

| class | what it is | why it is its own class | library members |
|---|---|---|---|
| **MEMORY** | unbounded-context exact retrieval; the KV footprint grows with sequence length | can copy an arbitrary token from arbitrary distance; no summarisation is forced | `softmax`, `sparse`, `differential`, `relu2`, `sigmoid` |
| **COMPRESSION** | bounded state; every token must pass through a fixed-size vector | summarisation is a hardware constraint, not a choice — this is what forces rule extraction | `mamba`, `mamba2`, `mamba3`, `mamba3_mimo`, `gdn`, `kda` |
| **FLOW** | no token mixing at all; pointwise channel transformation | changes representation without moving information between positions | `swiglu`, `geglu`, `vanilla`, `relu2_ffn` |

The class assignment above is a **hypothesis, pre-registered before
measurement**. Q1 is allowed to reject it. If the eleven sequence mixers do
not fall into two clusters along the memory/compression axis — if, say,
`gdn` behaves like `softmax` on the discriminating task — then the assignment
is wrong and the plan says so rather than regrouping to fit.

---

## 2. What is already true in the code (verified 2026-08-28)

Every claim below was checked against the tree today, not remembered.

**A lego is already a per-layer typed recipe.** `LegoSpec.layers` is a tuple of
five-axis dicts (`evolutionai/core/interfaces/lego.py:109`), and the shipped
presets are literally lists of
`{"position", "attention", "ffn", "norm", "cross"}` string dicts
(`evolutionai/config/growth.py:115`). A lego whose every layer names the same
attention kind is expressible today with no library change.

**The registry carries eleven sequence mixers and four channel mixers.**
`evolutionai/model/registry.py:213` registers `softmax`, `relu2`,
`differential`, `sigmoid`, `sparse`, `mamba`, `mamba2`, `mamba3`,
`mamba3_mimo`, `gdn`, `kda`; the FFN registry registers `swiglu`, `geglu`,
`vanilla`, `relu2_ffn`. Two of them (`kda`, `attn_res`) are marked
POOL-EXCLUDED pending an isolated A/B — this line is exactly that A/B's
natural home, and their exclusion is recorded rather than assumed.

**Arbitrary-index insertion is supported.** `DepthAdd.enumerate` yields "one
descriptor per legal insertion index"
(`evolutionai/mutation/operators/depth_add.py:38`). Q4 is therefore in scope:
a pure lego can be docked at a chosen depth, not only appended. This is the
axis a serial growing chain destroys and it is available to a direct
experiment.

**Docking is function-preserving.** `gate_init=1e-4`, and at gate exactly 0.0
`MaskedBlock` short-circuits to the base branch bit-identically — it does not
multiply by zero, it does not run the branch at all. This is what makes a
clean counterfactual possible and it is also the null canary (§6).

### The blocker: purity is NOT expressible today

`Block.forward` is unconditional (`evolutionai/model/block.py:86`):

    h = self.attention(self.norm(x, self.position), self.position)
    x = x + h
    x = x + self.ffn(...)

Both the sequence mixer and the channel mixer run in **every** layer, and
neither axis has a null variant: the attention registry has no `none`, and the
FFN registry has no `none`. The cross axis does have one (`NoneCross`,
registered at `registry.py:265`), so the pattern exists in the codebase — it
simply was never needed on these two axes.

**Consequence:** today a "pure MEMORY lego" is really memory + flow, and a
"pure COMPRESSION lego" is really compression + flow. The three classes cannot
be measured independently, which is the entire point of the experiment. This
is Phase 0's first item.

---

## 3. Phase 0 — four things that must be true before any measurement

Nothing is measured until all four hold. Each is small, each is checkable, and
each fails loudly rather than silently.

**0.1 — Null axes on the attention and FFN registries.**
Add a `none` kind to both, returning a **zero tensor**, not the identity map.
The block's forward is residual (`x = x + axis(...)`), so a zero return is a
true skip and an identity return would double the signal — the distinction is
the whole correctness of the change. Requirements: zero parameters, no
gradient path, and a test proving the block's output is **byte-identical** to
the same block with that branch removed. This is a library change (allowed —
the rule forbids experiment-to-experiment coupling, not library growth), and
it must be gated by the bit-identity test before anything downstream runs.

**0.2 — Purity is asserted, not assumed.**
A guard that takes a lego spec and refuses it unless every layer names exactly
one non-null mixing axis. Written as a behavioural test: construct an impure
spec on purpose and confirm the guard rejects it. A guard that greps its own
source text does not count.

**0.3 — Budget matching rule, pinned in pre-registration.**
Classes differ enormously in parameters and FLOPs per layer. Comparing them at
equal layer count measures capacity, not class. The rule: **match trainable
parameter count** across classes to within a pinned tolerance by varying inner
width and depth; record FLOPs, peak memory, state bytes per token and step
time as covariates. Those covariates are **recorded and never decide** — H1
applies here as everywhere: nothing is cut off because it was slow.

**0.4 — The null canary works.**
A lego with `none` on both mixing axes, docked and trained, must show
**exactly zero** measured effect. Not small — zero. If it does not, the
instrument is broken and the phase stops. This canary comes free once 0.1
exists, which is a good sign that 0.1 is the right change.

---

## 4. Q1 — the capability fingerprint

Small models, synthetic tasks, matched budget, several seeds. The point is not
"which block is better"; it is **which block can do what**, on tasks whose
required computation is known in advance.

| task | required computation | class that should win | the discriminator |
|---|---|---|---|
| **state tracking** (parity, flip-flop, mod-k counter) | carry a running state across arbitrary length | COMPRESSION | scored at **unseen length**; in-distribution accuracy alone does not separate |
| **associative recall** (key→value lookup, second-occurrence prediction) | bind a key to a value and retrieve it | MEMORY | recall at increasing distractor count |
| **exact copy at growing length** | reproduce an arbitrary sequence verbatim | MEMORY | **where** the fixed-state block breaks, predicted from its state bytes |
| **channel-only transform** (no token mixing needed) | pointwise map | FLOW suffices | the control: the other two must buy **nothing** here |

The fourth row is not filler. Without a task that a flow block solves alone,
the suite degenerates into "more capable wins everywhere" and separates
nothing. It is the test that proves the tests discriminate.

The third row is the sharpest one. A bounded-state mixer must fail past a
length its state capacity predicts — so the measurement is not "did it fail"
but "**did it fail where the capacity law says it would**". A prediction that
lands is far stronger evidence of a real class than a win on an average.

**Prior art in this repo, readable as evidence, never imported.**
`experiments/geometrodynamic_attention/2026-07-09-phase-memory-ablation/code/tasks.py`
already carries an induction/copy dataset and a bracket-nesting dataset, and
`experiments/differential_validation/2026-07-05-noise-cancellation/code/run_retrieval.py`
carries a retrieval harness. Under the clean-line rule these are read as proof
that the task shapes are learnable at this scale and then **rewritten here as
plain data with the file and date they were read from**. A copy is a
dependency the linter cannot see.

**Success criterion, pinned before running:** each class wins the task its
class predicts, does not win the tasks it should not, and the gap exceeds the
across-seed spread. The exact tolerances live in the pre-registration file, not
in code — an unrecorded threshold is one that can be tuned after seeing the
result.

**Failure is data.** A block that cannot be built at the matched budget, or
that diverges, is a recorded row with a reason, not a dropped run.

---

## 5. Q2 — does the fingerprint transfer to a live chain?

This is the crux, and Q1 alone is worthless without it. A block that tracks
state on parity may contribute something entirely different when docked at
depth 7 of a real 9M-parameter chain training on real Turkish text.

The weak version of this test — "does isolated loss drop predict live loss
drop" — is confounded by scale and would be easy to pass for the wrong reason.

**The strong version, which is the one this line runs: does the block's
isolated capability profile predict WHICH capability moves in the live
chain?** A MEMORY-class lego should move the chain's recall-shaped
measurements specifically; a COMPRESSION-class lego should move its
state-shaped ones. If the *identity* of what improves is predictable from the
fingerprint, transfer holds. If everything just moves loss by a similar
amount, the fingerprint is decorative and H-SEP fails at Q2.

Run on a real scale-1 chain, on real hardware (H13), at short horizon. Never a
single metric (project standard): loss, gradient vitality, gate trajectory,
per-layer gradient norm, and the capability deltas above.

---

## 6. Q3 — do effects add?

Dock `A` alone, `B` alone, then `A` then `B`, then `B` then `A`, all from the
same base and the same seed set.

    interaction = E(A then B) − E(A) − E(B)
    order effect = E(A then B) − E(B then A)

The interaction residual **is the answer to the whole question.** It is the
number the data factory's necessity turns on, and nobody has ever measured it.

Two findings are pre-committed as meaningful regardless of direction:

- a **large** residual says pure legos are not composable and a surrogate is
  genuinely needed — the factory is justified, for the first time by
  measurement;
- a **large order effect with a small residual** says composition works but
  sequence matters, which is a placement rule, not a surrogate.

The null canary runs in every cell: a gate-locked-at-zero lego must add exactly
zero, and if the arithmetic above ever reports otherwise for the canary, the
cell is void.

---

## 7. Q4 — is position a separate term?

The same pure lego docked at several depths, using the insertion-index support
already present in `DepthAdd`. Measures `g(p)`, and more importantly whether
`g` and `f` are entangled — whether the best class at shallow depth is the same
as at deep.

This is the axis a serial growing chain cannot ask about at all, because
everything appends after everything frozen. It is available here for free and
it is the strongest direct evidence for or against the modular-region design.

---

## 8. The decision rule — pinned before any result exists

Written now, so that no outcome can be rationalised after the fact.

| outcome | verdict | what happens to the data factory |
|---|---|---|
| Q1 fails | the three-class hypothesis is wrong | stands; the modular design loses its ground and is not built |
| Q1 passes, Q2 fails | classes are real but do not transfer | stands, now with a measured reason instead of an assumption |
| Q1+Q2 pass, Q3 residual large | composition is not additive | stands, but can be scoped smaller — the interaction is the only thing left to learn |
| Q1+Q2 pass, Q3 small, Q4 entangled | class and position interact | a placement table replaces the surrogate; the factory shrinks to the placement question |
| all four pass | **H-SEP holds** | the surrogate is unnecessary for pure legos; growth becomes a rule read off a measured table; the factory is retired or reduced to late-label collection |

**"Inconclusive" is a permitted verdict and must be written as inconclusive.**
The efficiency-base experiment was underpowered, said "no winner is declared",
and was summarised as a defeat — which was wrong. An unmeasurable question does
not become a negative answer. If power is insufficient, the plan records the
power and stops.

---

## 9. What this line does NOT do

- It does **not** design a new attention variant. The library has eleven and
  the question is which ones are the same thing, not how to add a twelfth.
- It does **not** build the modular / multi-region architecture. That design
  depends on this line's answer; building it first means hand-writing the
  growth trigger, which is the exact mistake this project exists to avoid.
- It does **not** tune the data factory's selection rule or touch its code.
- It does **not** hand-pin a memory/compression ratio. Pinning the ratio by
  hand is what NVIDIA did and what this project criticised; the ratio must
  fall out of measurement or not be claimed.

---

## 10. Standards inherited

The line lives at `experiments/block_algebra/2026-08-28-pure-lego-separability/`
and inherits the project's standards without exception:

- **Its only dependency is `evolutionai`.** It imports nothing from any other
  experiment and copies no file from one. (An earlier note in this session
  suggested reusing the data factory's recording modules — that was wrong and
  is withdrawn here. The precedents in §4 are read as evidence and rewritten.)
- **No clock decides.** Step counts only; wall time is recorded, never a
  criterion.
- **Failure is data.** Unbuildable and diverged runs are rows with reasons.
- **Never one metric.**
- **Constants live in the pre-registration**, not in code.
- **Guards test behaviour, not text**, and every guard is mutation-tested:
  break the behaviour on purpose, confirm the test turns red.
- **English only inside the line.**
- **Real hardware, real components** for Q2–Q4.
- **Each phase requires approval.**
- Architecture rules §3.8/§3.9: one-way import into `evolutionai`, no
  monkey-patching, concrete construction only in the line's own wiring, and
  the step loop is `TrainLoop`'s — this line drives one, it does not rewrite
  one.

**And the project's signature defect is checked at every module boundary:**
before a module is called done, the question is not "does the code run" but
"**does this module produce a measurement, or is it only keeping a record?**"

---

## 11. Phases and gates

| phase | content | gate |
|---|---|---|
| **A** | Pre-registration written and frozen: class assignment, task definitions, budget-matching rule and tolerance, success criteria, decision rule | user approves |
| **B** | Phase 0 items 0.1–0.4: null axes with the bit-identity proof, purity guard, budget matcher, null canary | bit-identity test green; canary reads exactly zero |
| **C** | Q1 — the fingerprint suite over all eleven sequence mixers and four channel mixers | classes separate, or the hypothesis is rejected in writing |
| **D** | Q2 — transfer to a live scale-1 chain on real hardware | reported per capability axis, not as one number |
| **E** | Q3 — additivity and order | the interaction residual is reported with its uncertainty |
| **F** | Q4 — position | reported |
| **G** | Verdict against §8's table, written before any of the above ran | user decides what happens to the data factory |

Phase B is where the answer could already arrive early: if the null canary
does not read exactly zero, nothing downstream means anything, and that is
worth knowing on day one.

---

## 12. Cost

Honest position: **the cost cannot be pinned before Phase B**, and this plan
will not invent a number. What is known:

- Q1 is small models on synthetic tasks. Roughly 15 mixers × 4 tasks ×
  several seeds, each a short run — hours of compute, not days.
- Q2–Q4 need a real scale-1 chain and short-horizon docked probes on the
  RTX 5060 Ti. That is GPU-hours to a few GPU-days depending on how many
  (class, position, pair) cells the pre-registration fixes.
- The comparison that matters: the data factory is scoped in **months**.

Phase A pins the cell counts; Phase B measures one cell and turns the estimate
into a number.

---

## 13. Open decisions for the user

1. **Class assignment.** §1's table puts five mixers in MEMORY and six in
   COMPRESSION. `relu2` and `sigmoid` are the doubtful ones — softmax-free but
   still unbounded-context. Keep them in MEMORY, or hold them out as
   unassigned and let Q1 place them?
2. **Scope of Q1.** All eleven sequence mixers, or a representative three
   (one per class plus the doubtful pair) first, expanding only if the classes
   separate?
3. **Whether `kda` and `attn_res` are un-excluded here.** Both are marked
   POOL-EXCLUDED pending an isolated A/B; this line is that A/B. Running them
   costs two more cells and settles a standing question.
4. **Whether Phase A's pre-registration is written before or after the data
   factory's remaining §1 items** (`PLAN_REMAINING_BEFORE_COLLECTION.md`) —
   those are collection-time and cannot be fixed later, but they only matter
   if the factory collects at all.
