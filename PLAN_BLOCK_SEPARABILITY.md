# Separating memory from learning, and tuning the pressure between them

Written 2026-08-28. Supersedes the first draft of this file, which asked the
wrong question — it planned to CLASSIFY the eleven existing mixers into three
groups. The direction is the opposite: the roles are defined from the theory of
learning, and for each role the cleanest layer is found, or built.

---

## 1. The thesis

Learning and memorisation are different operations, and the second suppresses
the first.

A model that can memorise, memorises. Extracting the essence of a thing is what
a model does **when memorising is unavailable to it.** So the difficulty of
memorisation is not an incidental property of an architecture — it is the
**control variable of learning.**

Two failure modes bound it:

- memorisation too **easy** → the model stores instead of abstracting; nothing
  is learned, and the surface is reproduced;
- memorisation **impossible** → forced compression destroys detail that was
  genuinely required; a summary that deletes the critical fact is worse than
  the fact.

Learning lives in a **narrow band between them.** Where that band is, for a
given layer family and a given load, is a number. Nobody in this project has
measured it. Everything below exists to measure it.

This is also the answer to "why not just one type": the two failure modes are
not points on a quality scale, they are opposite errors, and a single uniform
stack has to sit at one point on the dial for the whole model.

---

## 2. The design consequence: roles, not search

If the above is right, the growth problem changes shape completely.

Today: a generator emits ~100 random mixed legos per event, and a surrogate
trained on months of collected data ranks them. The surrogate is needed because
a mixed lego's effect cannot be read off its composition.

Instead: **define the jobs, then put the best layer for each job in.**

A lego is a stack of ONE layer type. There are two or three lego types, one per
role. Growth does not search — it asks which role the current signal calls for
and grows that organ. "Which lego, and where" does not get solved; it stops
being a question.

For that to be legitimate, four things must be measured first, and each of them
can come out against the design. They are §5–§8.

---

## 3. The roles, defined by job

The roles are **not** defined as "the set of library members that look alike".
They are defined by what the part is for, and the library is then searched — and
if necessary modified — to fill them.

**MEMORY — retain and retrieve exactly.**
Its job is fidelity, and it must be under **no pressure to abstract.** As good
at storing as the budget allows. Its failure mode is being forced to summarise.

**LEARNING — extract the rule.**
Its job is essence, and its capacity to memorise must be **deliberately
insufficient.** The insufficiency is not a limitation to be engineered away; it
is the mechanism. Its dial is state capacity, and finding the band is §6.

**FLOW — transform without moving information between positions.**
A pointwise map. Whether this is a third organ or an internal detail of the
other two is an open question, and §8 decides it rather than assuming. The user
has framed the design as "two or three types" and this is the one in doubt.

---

## 4. The cost constraint, and the two kinds of memory

Selection is not free of cost: a layer that is theoretically ideal but whose
VRAM grows with sequence length is not usable as a permanent organ. This
constraint is first-class, not a tiebreak.

But it must be applied to the right thing, because **there are two kinds of
memory and only one of them grows.**

| | what it stores | VRAM behaviour | where it lives in a real transformer |
|---|---|---|---|
| **context memory** | something present in this sequence, retrieved verbatim | KV grows with sequence length — an information-theoretic floor, not an engineering defect | softmax attention |
| **parametric memory** | knowledge held in weights | **fixed**, independent of sequence length | the FFN |

Exact recall over an arbitrary distance in the context *requires* storage that
grows with the distance. No layer design escapes that. So "a context-memory
layer with flat VRAM" is a contradiction, and asking for one wastes the search.

The useful consequence: **the knowledge store should be parametric, and
parametric memory is FFN-shaped, not attention-shaped.** In real transformers
the FFN is where facts are held; attention binds and routes. Under a VRAM
constraint the memory organ is therefore a **wide FFN**, with attention kept
deliberately narrow — and sublinear where used at all (sliding-window or sparse
KV, both already in this library as `sparse`).

This also reads NVIDIA's hybrid from the cost side rather than the ratio side:
roughly 50% MLP, 43% Mamba-2, 7% attention. Big store, big compressor, tiny
router.

And it agrees with the user's observation that the best learners are the
low-load families: the LEARNING role wants bounded state, which is exactly what
makes it cheap. Cost and role are aligned there, and only the router is
expensive.

**Recorded for every candidate layer, always:** parameters, FLOPs per token,
**state bytes per token**, KV growth class (flat / sublinear / linear), peak
memory, step time. These are recorded and **never decide a cutoff** — nothing is
stopped for being slow (H1). They enter selection as declared costs at the
point where a role is filled.

---

## 5. First: the instrument that tells learning from memorising

Nothing in §6–§8 is measurable without this, so it is built first.

The problem: on a task with a clean rule and no surface detail (plain parity),
there is nothing to memorise, so every model that succeeds looks like a
learner. On real text there is so much to memorise that the two are inseparable.
Neither end measures the thing.

**What is needed is a task family with a known rule AND memorisable surface, in
a dialable ratio.** Then two scores are read separately from the same model:

- **rule score** — accuracy on held-out instances the rule covers but the
  training set never showed, including at unseen length;
- **memorisation score** — accuracy on the training instances' arbitrary
  surface detail, which the rule does not determine.

A memoriser scores high on the second and low on the first. A learner does the
reverse. **A layer that scores high on both has not separated them, and that is
itself a finding**, not a success.

The instrument is validated before use: a deliberately over-capacity model must
show the memoriser signature, and a deliberately starved one must show neither.
If the instrument cannot produce those two known signatures on demand, it is not
measuring what it claims and the phase stops.

Prior art in this repo, readable as evidence and rewritten here as plain code
(never imported — the clean-line rule):
`experiments/geometrodynamic_attention/2026-07-09-phase-memory-ablation/code/tasks.py`
(induction/copy, bracket nesting) and
`experiments/differential_validation/2026-07-05-noise-cancellation/code/run_retrieval.py`.

---

## 6. The central measurement: the pressure sweep

This is the experiment the whole program rests on.

Hold the task fixed, hold the parameter budget fixed, and **sweep the
memorisation capacity of the learning part** — state bytes per token. Plot the
rule score and the memorisation score against it.

The thesis predicts a **band**: rule score rises as capacity falls (memorising
stops being available) and then collapses when capacity falls below what the
rule itself needs. Non-monotonic, with a maximum somewhere in the middle.

Three outcomes, all informative:

- **a band exists** → its location is the number the architecture is built on,
  and the LEARNING organ is sized to it rather than guessed;
- **monotonic — more capacity is always better** → the thesis is wrong as
  stated, forced compression does not produce abstraction here, and the
  two-organ design loses its foundation;
- **flat** → the dial does not control what the thesis says it controls, and
  the instrument or the thesis is wrong. Either way, written as such.

The dial has a handle in the code already: `d_state` is an explicit constructor
argument (`evolutionai/model/axes/attention/mamba2.py:155`, default 64), so the
sweep is a configuration sweep, not a rewrite.

**Whether the band is a property of the layer family or of the task** is the
follow-up, and it is asked by repeating the sweep on a second family and a
second load level. A band that moves with the task is a tuning rule; a band
that holds is a design constant.

---

## 7. The memory role: capacity per byte

For the MEMORY organ the question is not "does it learn" but **how much can be
stored and retrieved faithfully, per parameter and per byte of VRAM, and how
does retrieval degrade as the store fills.**

Measured for each candidate:

- storage capacity — facts retained before retrieval degrades;
- retrieval fidelity under distractors;
- **the degradation curve**, which is the discriminating measurement: a bounded
  store must fail past a load its capacity predicts, and a prediction that
  lands where the capacity law says is far stronger evidence than a win on an
  average;
- and the §4 cost vector, with KV growth class stated.

Candidates are drawn from both sides of the §4 table — wide FFN variants
(`swiglu`, `geglu`, `vanilla`, `relu2_ffn`) for the parametric store, and
attention variants (`softmax`, `sparse`, `differential`) for context retrieval —
because the whole point of §4 is that these are different jobs and the plan must
not assume the answer is attention.

---

## 8. Purity: are the two organs actually separable?

The design assumes a part can be **mostly memory** and another **mostly
learning**. That has to be shown, not assumed, and the test is an opposed one:

- the MEMORY organ should score high on memorisation and **low on rule
  extraction**;
- the LEARNING organ should score high on rule extraction and **low on
  memorisation**.

If one layer wins both, the roles are not separable in this library and the
two-organ split is not a real architectural distinction — it is a name for two
ends of a single quality axis, and the whole design collapses to "make it
better". That outcome is permitted and must be written plainly if it happens.

This section also decides the FLOW question: if the pointwise part carries the
parametric store (§4 says it does in real transformers), then FLOW is not a
third role but the substance of the MEMORY organ, and the design has **two**
lego types, not three.

### The blocker that must be cleared first

Purity is not expressible in the code today. `Block.forward`
(`evolutionai/model/block.py:86`) is unconditional —

    x = x + attention(norm(x, position), position)
    x = x + ffn(norm(x, position))

— and neither axis has a null variant: the attention registry has no `none`,
the FFN registry has no `none` (`evolutionai/model/registry.py:213`). So every
lego today is mixer + FFN, and a "pure" organ cannot be built.

The fix is small and the pattern already exists on the cross axis
(`NoneCross`, `registry.py:265`): add a `none` kind to the attention and FFN
registries returning a **zero tensor**, not the identity map — the block's
forward is residual, so a zero return is a true skip while an identity return
would double the signal. Zero parameters, no gradient path, and a test proving
the block's output is byte-identical to the same block with that branch
removed.

It also yields the instrument canary for free: a lego with `none` on both
mixing axes must measure **exactly zero** effect. Not small — zero. If it does
not, the instrument is broken and nothing downstream means anything.

---

## 9. The design lane: modify when the shelf is not clean

If no existing layer fills a role cleanly, the role is filled by **modifying
one**. This is not a fallback; it is expected, and the search space of small
modifications is where the leverage is.

Evidence that it is cheap: in a prior experiment (not on this machine), an SSM
that could not learn parity at all became perfect — including out of
distribution — from a single change to its decay parameterisation, allowing
negative eigenvalues. Same family, same budget, same data. One line moved the
layer from one capability class to another.

**Two concrete targets, found in this tree today:**

**9.1 — The decay range is locked to (0,1).** `mamba2` documents it explicitly:
`A = -exp(A_log)` is strictly negative, so `exp(dt*A)` lies in `(0,1)` and *"the
recurrence decays, never grows"* (`mamba2.py:24-27`). A strictly positive decay
cannot flip sign, and sign flipping is what a two-state automaton needs. So the
library's state-based family may have its state-tracking capability **disabled by
parameterisation, not by architecture** — which is precisely the LEARNING role's
core competence. Testing a variant whose decay may be negative is a small,
well-scoped change and it is the first thing the design lane should try.

**9.2 — State capacity as a first-class knob.** `d_state` exists
(`mamba2.py:155`) and is the dial §6 sweeps. Whether the useful band sits at a
value the default (64) is anywhere near is unknown.

Anything designed here is a library change with the same discipline as any
other: function-preserving where it must be, guarded by a behavioural test, and
proved not to change existing behaviour when disabled.

---

## 10. Only then: two or three lego types, growing autonomously

If §5–§8 come out in favour, the architecture follows:

- **two or three lego types**, each a stack of a single layer type, one per
  role, each sized from a measured number rather than a guess;
- each organ **grows on its own**, and the growth trigger reads **which role
  the signal calls for** — not which of a hundred random candidates ranks
  highest;
- the memory/learning ratio is not pinned by hand. Hand-pinning it is what
  NVIDIA did and what this project criticised. It comes out of §6 and §7 or it
  is not claimed.

The trigger itself — what signal says "this organ is the one that is short" — is
**not designed in this plan**. It is the next question, and it depends on §6's
answer. Writing it now would mean hand-writing the rule this whole program
exists to measure.

---

## 11. The decision rule, pinned before any result exists

| outcome | verdict | consequence for the data factory |
|---|---|---|
| the instrument (§5) cannot produce the two known signatures on demand | not measurable yet | stands; fix the instrument before anything else |
| §6 sweep is monotonic or flat | the pressure thesis is wrong as stated | stands; the two-organ design is not built |
| §8 shows one layer wins both opposed tests | roles are not separable | stands; "memory vs learning" is a name, not an architecture |
| §6 band exists, §7 gives a store, §8 separates | **the design is grounded** | reduced — growth becomes a role decision read off measured numbers, not a ranking over random mixtures |

**"Inconclusive" is a permitted verdict and is written as inconclusive.** The
efficiency-base experiment was underpowered, said "no winner is declared", and
was summarised as a defeat — which was wrong. An unmeasurable question does not
become a negative answer.

This line does not pause, delete or modify the data factory. It tests whether
the factory is necessary, and it must be able to answer yes.

---

## 12. What this line does NOT do

- It does not rank legos or tune a selection rule.
- It does not build the multi-region architecture. That depends on this line's
  answer; building it first means hand-writing the growth trigger.
- It does not pick a memory/compression ratio by hand.
- It does not add a twelfth attention variant for its own sake. Layers are
  designed here only to fill a role that the shelf does not fill cleanly.

---

## 13. Standards inherited

The line lives at
`experiments/block_algebra/2026-08-28-memory-learning-separation/` and inherits
the project's standards without exception:

- **Its only dependency is `evolutionai`.** It imports nothing from another
  experiment and copies no file from one. (An earlier note in this session
  suggested reusing the data factory's recording modules — withdrawn; the
  precedents in §5 are read as evidence and rewritten as plain code with the
  file and date they were read from.)
- **No clock decides.** Step counts only; wall time and memory are recorded,
  never criteria.
- **Failure is data.** Unbuildable and diverged runs are rows with reasons.
- **Never one metric** — every claim carries rule score, memorisation score and
  the §4 cost vector.
- **Constants live in the pre-registration**, not in code.
- **Guards test behaviour, not text**, and every guard is mutation-tested:
  break the behaviour on purpose, confirm the test turns red.
- **English only inside the line.**
- **Real hardware, real components.**
- **Each phase requires approval.**
- §3.8/§3.9: one-way import into `evolutionai`, no monkey-patching, concrete
  construction only in the line's own wiring, and the step loop stays
  `TrainLoop`'s.

**And the project's signature defect is checked at every module boundary:**
before a module is called done, the question is not "does the code run" but
"**does this module produce a measurement, or is it only keeping a record?**"

---

## 14. Phases and gates

| phase | content | gate |
|---|---|---|
| **A** | Pre-registration frozen: role definitions, task family, the two scores, sweep grid, cost vector, success criteria, decision rule | user approves |
| **B** | The null axes (§8 blocker) with the bit-identity proof; the purity guard; the zero-effect canary | canary reads **exactly** zero |
| **C** | The instrument (§5), validated against the over-capacity and starved signatures | both known signatures reproduce on demand |
| **D** | The pressure sweep (§6) — the central measurement | a band, or a written rejection of the thesis |
| **E** | The memory role (§7) — capacity per byte, degradation curve, cost vector | a store is identified, or none qualifies under the VRAM constraint |
| **F** | Purity (§8), which also decides two organs vs three | separable, or written as not separable |
| **G** | Design lane (§9) if and only if a role is unfilled — starting with the decay range | the modified layer beats the shelf on its role's test |
| **H** | Verdict against §11's table, written before any of it ran | user decides |

Phase B can end the program early in the good way: if the canary does not read
exactly zero, nothing downstream means anything and that is worth knowing on
day one.

---

## 15. Open decisions for the user

1. **Two organs or three.** §8 decides it empirically, but the pre-registration
   must say which is the hypothesis being tested. §4's argument (the FFN is the
   parametric store) points at **two**: a memory organ that is FFN-heavy with a
   narrow router, and a learning organ with bounded state.
2. **The task family for §5.** This is the hardest design choice in the plan —
   the rule and the memorisable surface have to be independently dialable.
   Worth settling before Phase A is frozen.
3. **Whether the design lane (§9) is in scope from the start**, i.e. whether
   the negative-decay variant is built in Phase D alongside the sweep rather
   than waiting for a role to come out unfilled. It is cheap and it targets the
   LEARNING role's core competence.
4. **How the VRAM constraint enters selection**: as a hard ceiling declared in
   the pre-registration, or as a recorded cost that the verdict weighs. H1 says
   a clock may never decide; memory is not a clock, but the same reasoning
   applies to anything that varies with the machine.
