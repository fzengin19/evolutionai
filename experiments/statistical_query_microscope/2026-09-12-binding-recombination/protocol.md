# Protocol — binding and recombination microscope

**Status: specification only.** No code and no GPU run belongs to this
delivery. The next delivery may write code; it may not change a number in
`preregistration_b.md` to do it.

The frozen numbers are in **`preregistration_b.md`**. `preregistration.md` is
pre-registration A, superseded on 2026-09-12 and kept as the record of a defect
worth being able to read: it held out atomic symbols, whose output rows would
never have been trained, so its headline condition would have failed for a
reason unrelated to the relation. Nothing was collected under it.

---

## 1. The question

A learned sequence model can solve tasks whose mechanism nobody has written
down. This experiment asks whether one such mechanism can be written down —
on a task where the answer is already known, so that "written down correctly"
is checkable rather than plausible.

> On a synthetic corpus carrying a known binding/recombination relation, does
> a small learned language model acquire the relation on held-out triples;
> and if it does, can an explicit, target-blind statistical query reproduce a
> substantial part of its held-out advantage on those same triples?

Two answers are of interest and they are **reported separately**:

- **ground truth** — does the query get the right answer?
- **imitation** — does the query behave like the model, including where the
  model is wrong?

A query that is right where the model is wrong has not explained the model.
A query that is wrong exactly where the model is wrong has.

## 2. What this experiment is not

- It is **not** a stage of any other project's delivery order. It consumes no
  relational family, no `support+f6` distribution, and no code from a sibling
  repository.
- It is **not** a claim about natural text. The corpus is generated.
- It does **not** promote anything. A query that passes the gate below becomes
  a *candidate*, and a candidate is promoted only by a separate experiment
  that states its inputs, its consumer, its cost and its falsifier first.
- Attention maps, hidden states and probing classifiers are **not results**.
  They may nominate an ablation. Only a controlled intervention — changing one
  observable condition in the input and measuring the behaviour change — may
  nominate a candidate query.

## 3. The task

One example is a **scene** followed by a **query**, and the target is the
single symbol that answers it.

    <bos> a3 r1 o7 ; a8 r2 o7 ; a1 r1 o2 ; a5 r3 o9 ; ? r1 o7 =>  a3

Facts bind an **agent** to a (**relation**, **object**) key. The query names a
key that occurred exactly once in the scene and the target is the agent bound
to it. Distractors are deliberate: at least one other fact shares the queried
relation and at least one other shares the queried object, so neither field
alone identifies the answer.

The target is one token. The model is scored on next-token prediction at the
`=>` position and nowhere else; every deterministic query is scored on exactly
the same position of exactly the same prefix.

### 3.1 Counterfactual pairs

Every evaluation example is generated as a **pair**. The counterfactual swaps
which agent is bound to the queried key with the agent bound to another fact,
and changes nothing else:

    <bos> a3 r1 o7 ; a8 r2 o7 ; a1 r1 o2 ; a5 r3 o9 ; ? r1 o7 =>  a3
    <bos> a5 r1 o7 ; a8 r2 o7 ; a1 r1 o2 ; a3 r3 o9 ; ? r1 o7 =>  a5

The two members have the **same token multiset**, the same length, the same
query, and the same set of agents present. Any unigram, marginal or
bag-of-tokens predictor is therefore forced to give them the same answer, and
must be wrong on one of them. A model that tracks the binding flips its answer.
**Pair-flip rate** is a first-class metric, not a diagnostic.

#### What the pair does and does not neutralise

It is worth being exact, because the usual claim here is overstated.

The pair is **exactly invariant** under any predictor that reads the prefix as
a bag of tokens: unigram frequency, presence, token counts, scene-level
marginals. Such a predictor must answer both members identically and is
therefore wrong on one of them, capped at chance by construction.

It is **not** invariant under local bigrams, and it cannot be: the pairing is
what the swap changes, and the pairing is visible in the `agent relation`
adjacency. That is by design, not an oversight — a pair invariant under every
local statistic would be unanswerable from its own prefix. The difficulty grid
carries the control instead: because at least one other fact shares the queried
relation and at least one other shares the queried object, a bigram keyed on a
single field is ambiguous between two facts and is capped at one half. Only a
key on **both** fields resolves it.

So the two controls have different jobs, and both are measured rather than
assumed: the pair rules out bag-of-tokens predictors, and the distractor
structure rules out single-field ones. `key_relation` and `key_object` in §5
are exactly those single-field predictors, present so the cap is a number in
the results and not an argument in this file.

### 3.2 Recombination, and why no symbol is held out

The obvious split — hold out a block of agent and object *names* and ask
whether the relation transfers to them — is wrong here, and pre-registration A
had it. A symbol that never appears in training keeps its embedding and its
unembedding row at initialisation. The model cannot select it for any reason
connected to the task, so the condition would fail at every model size and the
failure would measure an untrained output row. That is not a null result about
binding; it is a null result about nothing.

So **every symbol appears in training** and what is held out is **which triples
occur**. The triple space `agent x relation x object` is partitioned by an
arithmetic rule with no seed in it (`preregistration_b.md` §2) into train,
calibration, dev and test blocks, with every agent and every relation
represented in every block.

| condition | queried triple | asks |
|---|---|---|
| `seen` | train block | did it memorise? carries no claim |
| `novel_combination` | test block | does the relation hold over a pairing never trained on? |

The binding is always *stated in the scene*, so a held-out triple is answerable
from the prefix alone. What the hold-out removes is the option of answering it
from training co-occurrence. Distractor facts are always drawn from the train
block, so no distractor carries split information.

A genuine compositional unseen-name test — names composed of sub-tokens that
were themselves trained — is a **second pre-registration**, not an extension of
this one. It is a different claim and it needs a different vocabulary design.
### 3.3 Difficulty axes, varied independently

Frozen in `preregistration_b.md` §5 and crossed with the split conditions:

1. **facts per scene** — sets chance level and the number of distractors;
2. **distance** — how many facts separate the bound fact from the query;
3. **distractor structure** — how many facts share the queried relation, and
   how many share the queried object.

Every number reported in the results is reported per cell of this grid, not
only pooled. A single pooled accuracy hides exactly the dependence this
experiment exists to find.

## 4. The learned instrument

A small decoder model from `evolutionai.model`, driven by the library's own
`TrainLoopImpl`. The step loop is not rewritten and it is not reimplemented:
the experiment constructs one and drives it.

Wiring is the experiment's own. `evolutionai/orchestration/wiring.py` is the
package's composition root and is **not modified**; this experiment has a
single local composition root under `code/`, which mirrors the rule rather than
reaching into the package's copy of it. Pre-registration A said both things in
two different sections; this is the one that holds.

The grid is **model size × seed**, frozen in `preregistration_b.md` §7. Size is on
the grid because a relation a model acquires only at one size is a fact about
that size; seed is on the grid because one seed is an anecdote. A size/seed
cell that fails to train is **recorded as a failure**, never quietly dropped
and never replaced by another cell.

Training stops on a frozen step budget, not on a clock and not on a
dev-set-watching early stop chosen after the fact. Checkpoints and determinism
come from the library's own components.

### 4.0 Exactly what is used from the library

Named here so that "uses the public infrastructure" is a checkable statement
and not a posture. These, and nothing else:

| purpose | symbol |
|---|---|
| architecture config | `evolutionai.config.model.ModelConfig` |
| model builder | `evolutionai.model.builder.ModelBuilder` |
| step loop | `evolutionai.training.loop.TrainLoopImpl` |
| evaluation | `evolutionai.training.evaluator.EvalDriver` |
| checkpoints | `evolutionai.training.checkpoint.AtomicCheckpointStore` |
| determinism | `evolutionai.runtime.determinism.set_best_effort_determinism` |

What is **not** used, stated because these are the repository's centre of
gravity and the exception would erode if they crept in: the growth controller,
the lego generator, the docking and gate machinery, the tournament, the triage,
the probe ladder, the data-factory line, and every other experiment's code.
This experiment trains one fixed model per cell to a fixed step budget. Nothing
grows.

The corpus is this experiment's own: a local dataset and a local val stream
satisfying the library's corpus contract. `orchestration/wiring.py` is not
modified; the experiment has its own small composition root under `code/`,
mirroring the rule that concrete instantiation happens in one file.

### 4.1 Two evaluation universes, never mixed

A distribution needs a universe and a chance level needs the same one.
Pre-registration A named the full answer vocabulary and then quoted
`1 / facts_per_scene` as chance, which are two different universes in one
sentence. They are separated here and every reported number names its own.

**U-full**, all 138 tokens — the model's actual output space. NLL of the true
agent, top-1/3/5, rank of truth; chance at top-1 is `1/138`. The **model only**:
a query assigns no probability to `;` or `?` and scoring it here would be a
category error.

**U-scene**, the `F` distinct agents present in the scene, renormalised —
chance `1/F`. Every model-versus-query comparison lives here, and so does every
accuracy the gate reads. The model's U-scene distribution is its U-full
distribution restricted and renormalised, with no smoothing.

Both are reported. U-full says whether the model learned the language at all;
U-scene says whether it solved the task, and it is the only universe in which
the model and a query are comparable objects.

### 4.2 What is frozen from the model, per example

Written once to disk, per (size, seed), before any query is written:

- the **full U-full distribution** at the `=>` position, and the U-scene
  restriction derived from it;
- **top-1, top-3, top-5** with probabilities, in both universes;
- the **rank of the true answer**, in both universes;
- all of the above for the example's **counterfactual partner** — this is the
  intervention: one observable condition changed, everything else held. The
  **change in the distribution** across the pair is frozen, not only the change
  in the argmax, because a model that shifts mass without moving its argmax has
  still responded and a query that must imitate it has to reproduce the shift.

Everything downstream reads this file. The model is never re-run to answer a
question a query raised, because a model re-run after seeing a query's result
is a model tuned to that query.

## 5. The deterministic queries

Every query is **target-blind**: it reads the prefix and nothing else. It never
sees the answer, the split label, the difficulty cell, or the model's output.
This is mechanical, not a promise — the query functions receive the prefix
only.

Every query returns a distribution over **U-scene**, and
`preregistration_b.md` §9 freezes each one completely: what it selects, the
single shared smoothing constant, the tie-break, and what it does when nothing
matches. Without that, total variation and Spearman have no definition and the
imitation metrics could be argued into any value after the fact.

**Shortcut bases** — every target-blind predictor that does not use the
binding. Their per-cell maximum is `best_shortcut`, the gate's denominator:
`presence`, `marginal`, `recency`, `position`, `suffix_backoff`.

**Structural bases** — candidate written-down mechanisms: `key_exact`,
`key_relation`, `key_object`.

`key_exact` is the hypothesis. `key_relation` and `key_object` are its two
halves, present so that "which field carries it" is measured rather than
assumed — each is ambiguous between two facts by the distractor structure and
is therefore capped at one half.

`suffix_backoff` sits with the shortcuts, and the reason is worth writing down
because the first draft had it the other way. A suffix model predicts **what
followed** the longest matching suffix. The prefix ends `? r1 o7 =>`; the
earlier occurrence of `r1 o7` is followed by `;`, not by the agent. Getting the
agent requires reading what **preceded** the key — a key-to-value lookup, not a
continuation. So it is a plain sequence statistic that does not use the
binding, which is the definition of a shortcut here. Putting it in the
denominator makes the gate strictly harder, which is the direction a correction
should go.

The list may be **extended** by a controlled intervention that nominates a new
carrier, recorded with that intervention and the date. It may not be extended
by inspecting results and adding whatever fits.

### 5.1 `distance = 0` is a positive control, not a difficulty cell

At `distance = 0` the bound fact is the last fact before the query, so
`recency` answers correctly every time and `best_shortcut` is 1.0. That cell
therefore cannot contribute to G2 — its denominator is zero — and it is not
pooled into any headline. It has a different job: if `recency` does **not**
score 1.0 there, the generator or the scorer is broken and the run stops. It is
this experiment's empty canary.

G1 and G2 are computed over `distance in {2, 5}` only. The pre-registration
says so; it is not a decision taken after seeing a denominator.

The list may be **extended** by a controlled intervention that nominates a new
carrier. It may not be extended by inspecting results and adding whatever fits.
An added query is recorded with the intervention that nominated it and the date.

## 6. Metrics

Per (condition x difficulty cell x size x seed). Every number names its
universe.

**Raw model behaviour — U-full.** NLL of the true agent, top-1/3/5, rank of
truth. Reported, not gated: it says whether the model learned the language.

**Ground truth — U-scene.** Accuracy; pair-flip rate (the fraction of
counterfactual pairs answered differently); pair-correct rate (the fraction
answered correctly on **both** members). For the model and every query.

**Imitation of the model — U-scene.**

- top-1 agreement;
- total variation distance between the query's distribution and the model's;
- Spearman correlation of the two rankings;
- **top-1 agreement conditioned on the model being wrong** — the sharp one. A
  query that matches the model only where the model is right has matched the
  task, not the model;
- **pair-response match**: does the query's top-1 flip on the same pairs the
  model's flips on. The intervention is the only place the two are asked the
  same question about the same change.

Chance is stated beside every accuracy and it is per cell, never one global
number: `1/F` in U-scene, `1/138` in U-full.

## 7. The gate

Frozen thresholds are in `preregistration_b.md` §10. The shape, and the reason
for each:

**G0 — dev, once.** G1's condition is checked on the dev block before a single
test-block example is scored, so the test block meets the gate exactly once.
A dev failure stops the run; it does not license a second grid.

**G1 — the instrument works.** The model must genuinely have the relation on
held-out triples: accuracy over `best_shortcut` by a frozen margin, and a
pair-flip rate over a frozen floor. If G1 fails at every size, the experiment
reports that the task was not learned at this grid and **stops**. It does not
proceed to explain a behaviour that does not exist.

**G2-truth — the query is right.** A structural query must recover a frozen
fraction of the model's advantage over `best_shortcut`, on the same cells and
the same examples.

**G2-imitation — the query is wrong where the model is wrong.** A frozen
fractional reduction in total variation distance to the model relative to
`best_shortcut`, **and** a frozen floor on top-1 agreement over the examples
the model got wrong, **and** a minimum count of such examples. Below that
count the cell reports `n/a` and never a pass: a gate a small denominator can
satisfy is not a gate.

The two G2 gates are separate because the two goals are separate. A query may
pass G2-truth and fail G2-imitation — it solves the task without explaining the
model — and that outcome has to have somewhere to land, or it gets narrated
into a success after the numbers are in. Pre-registration A had no number at all
on the imitation side, which is exactly the door this closes.

### 7.1 The falsifier

Stated before the run, so the experiment can fail rather than merely finish.

The claim under test is: *the model's held-out advantage on this relation is
reproducible by an explicit target-blind query over the same prefix.*

It is falsified if G1 passes and G2 fails — the model demonstrably has the
relation on held-out triples, every structural query recovers less than half
of its advantage, and the bootstrap intervals separate them. That outcome is a
real result and is reported as one: on this task, at this grid, the model's
behaviour was not written down by any query in the pre-registered list.

It is **not** falsified by G1 failing. That says the instrument did not work,
and the experiment stops without a claim in either direction.

A query that passes G2 on ground-truth accuracy while failing the
agreement-conditioned-on-model-wrong metric falsifies the *imitation* claim
while leaving the *ground truth* claim standing. The two are reported
separately precisely so this case has somewhere to land.

**Undecided is written as undecided.** If the grid has insufficient power to
separate two queries, the result is that it does not separate them. A
question that could not be measured is never converted into a negative verdict.

## 8. Isolation

- Lives entirely under this directory. Imports from `evolutionai` only.
- Imports and copies **nothing** from another experiment. Old experiment code
  may be read as evidence; any expectation that must match is rewritten here as
  plain data with the file and date it was read from.
- Changes nothing in the `evolutionai/` package, and monkey-patches nothing.
- Repository conventions apply unchanged: English sources, constants in the
  pre-registration rather than in code, real hardware for the tests, one-way
  imports, and the naming gate.

## 9. Scheduling

The only cross-project constraint is the machine. A training run in this lane
must not overlap a timed device run in the sibling repository; those runs are
measured on wall clock and a shared GPU invalidates them. Scheduling is the
owner's, announced before the run starts.

## 10. Deliveries

1. **This specification** and `preregistration_b.md`. No code, no run.
2. The generator and its tests: the block rule, pairs, difficulty grid, the
   leakage suite and the manifest hash, and a
   test that a counterfactual pair has an identical token multiset.
3. The training grid and the frozen model outputs of §4.1.
4. The query bases and the metrics of §6, read off the frozen outputs.
5. `findings.md`: the gate's verdict, per cell, including "undecided".

Each stops for approval. A delivery that reaches the end of its list and has
produced no measurement is a delivery that kept a ledger — the repository's own
recurring defect — and is reported as such.

## 11. Cost

An estimate of the shape, not of the number. The parameter counts are
deliberately absent: they are read from `ModelBuilder` and written to the
manifest before the first training step, because a specification that guesses
its own cost has not costed anything.

    corpus generation      400,000 training + 64,000 evaluation + 44,000
                           calibration scenes, host only
    optimizer calibration  2 runs x 20,000 steps, size_b, calibration block
    training               9 cells x 20,000 steps, seq_len 64, batch 64
    frozen outputs         9 model cells x 16 evaluation cells x 2,000 examples
                           = 288,000 forward passes, one pass each
    queries and metrics    host only, reads the frozen outputs

`seq_len 64` rather than 512 is most of this budget: the longest scene is 37
tokens, and the earlier 512 would have spent three quarters of every step on
padding.

The number that matters for scheduling is not the total but the overlap: no run
here may be in flight while a timed device run is in flight in the sibling
repository.

## 12. Decisions, and the one still open

Taken 2026-09-12, before any datum existed. The full list with reasoning is
`preregistration_b.md` §11.

1. **No symbol is held out.** Only triples are. A compositional unseen-name
   test is a second pre-registration.
2. **Two universes**, U-full and U-scene, each with its own chance level.
3. **Every query's distribution is fully specified** — selection, smoothing,
   tie-break, empty match — because TV and Spearman are otherwise undefined.
4. **G2 splits** into G2-truth and G2-imitation, the second with two numeric
   thresholds and a power floor.
5. **`suffix_backoff` is a shortcut**, in the gate's denominator.
6. **The optimizer is chosen on a dedicated calibration block**, by a frozen
   two-point grid and a frozen selection rule, then fixed for all nine cells.
7. **`max_seq_len = 64`**, derived from the grammar; parameter counts recorded
   from the builder, never estimated.
8. **The triple split is an arithmetic rule with no seed**, with leakage tests
   and a manifest hash.
9. **The composition root is the experiment's own.** `wiring.py` is untouched.
10. **`distance = 0` is a positive control**, excluded from the gates.
11. **Dev is spent once**, on G0.

**Still open, because it needs a run this delivery may not make:** nothing in
the scientific contract. The remaining unknown is whether the calibration grid
of `preregistration_b.md` §8 finds a setting that trains at all. If neither
learning rate does, that is the first reportable result and it is a fact about
the grid, not a licence to widen it without a new pre-registration.
