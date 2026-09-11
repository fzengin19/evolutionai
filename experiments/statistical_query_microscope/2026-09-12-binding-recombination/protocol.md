# Protocol — binding and recombination microscope

**Status: specification only.** No code and no GPU run belongs to this
delivery. The next delivery may write code; it may not change a number in
`preregistration.md` to do it.

---

## 1. The question

A learned sequence model can solve tasks whose mechanism nobody has written
down. This experiment asks whether one such mechanism can be written down —
on a task where the answer is already known, so that "written down correctly"
is checkable rather than plausible.

> On a synthetic corpus carrying a known binding/recombination relation, does
> a small learned language model acquire the relation on held-out families;
> and if it does, can an explicit, target-blind statistical query reproduce a
> substantial part of its held-out advantage on those same families?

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

### 3.2 Recombination and the family split

Names are generated in **families**. A family is a disjoint block of agent and
object symbols produced by the generator; no symbol belongs to two families.
Splits are by family and by combination, never by shuffling rows:

| condition | agents/objects | (agent, relation, object) triple |
|---|---|---|
| `seen` | training families | occurs in training |
| `novel_combination` | training families | never occurs in training |
| `novel_names` | held-out families | never occurs in training |

`novel_combination` asks whether the relation generalises over pairings;
`novel_names` asks whether it generalises over identity. Both are reported;
neither substitutes for the other. `seen` exists to detect memorisation and
carries no claim.

### 3.3 Difficulty axes, varied independently

Frozen in `preregistration.md` and crossed with the split conditions:

1. **facts per scene** — sets chance level and the number of distractors;
2. **distance** — how many facts separate the bound fact from the query;
3. **distractor structure** — how many facts share the queried relation, and
   how many share the queried object.

Every number reported in the results is reported per cell of this grid, not
only pooled. A single pooled accuracy hides exactly the dependence this
experiment exists to find.

## 4. The learned instrument

A small decoder model from `evolutionai.model`, driven by the library's own
`TrainLoop` through `orchestration/wiring.py`. The step loop is not rewritten.

The grid is **model size × seed**, frozen in `preregistration.md`. Size is on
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

### 4.1 What is frozen from the model, per example

Written once, to disk, before any query is written:

- the **full next-token distribution** over the answer vocabulary at the `=>`
  position;
- **top-1, top-3 and top-5** symbols with their probabilities;
- the **rank of the true answer**;
- the same four for the example's **counterfactual partner** — this is the
  intervention: one observable condition (which agent is bound to the queried
  key) changed, everything else held. The **change in the distribution** across
  the pair, not only the change in the top-1, is what is frozen, because a
  model that shifts mass without changing its argmax has still responded and a
  query that must imitate it has to reproduce that shift.

Everything downstream reads this file. Nothing re-runs the model to answer a
question a query raised, because a model re-run after seeing a query's result
is a model tuned to that query.

## 5. The deterministic queries

Every query is **target-blind**: it reads the prefix and nothing else. It never
sees the answer, the split label, the difficulty cell, or the model's output.
This is mechanical, not a promise — the query functions receive the prefix
only.

Two bases, and the distinction is the point.

**Shortcut bases** — every target-blind predictor that does not use the
binding. Their maximum is `best_shortcut`, the denominator of the gate:

| id | reads |
|---|---|
| `marginal` | the answer's unconditional frequency |
| `recency` | the most recent agent symbol in the prefix |
| `position` | the agent at a fixed offset from the query |
| `presence` | uniform over the agents present in the scene |
| `suffix_backoff` | the longest matching suffix of the prefix, backing off |

**Structural bases** — candidate written-down mechanisms:

| id | reads |
|---|---|
| `key_exact` | the fact whose (relation, object) both match the query |
| `key_relation` | the facts whose relation matches |
| `key_object` | the facts whose object matches |

`key_exact` is the hypothesis. `key_relation` and `key_object` are its two
halves, present so that "which field carries it" is measured rather than
assumed.

`suffix_backoff` sits with the shortcuts, and the reason is worth writing down
because the first draft had it the other way. A suffix model predicts **what
followed** the longest matching suffix. The prefix ends `? r1 o7 =>`; the
earlier occurrence of `r1 o7` is followed by `;`, not by the agent. Getting the
agent requires reading what **preceded** the key — a key-to-value lookup, not a
continuation. So `suffix_backoff` is a plain sequence statistic that does not
use the binding, which is exactly the definition of a shortcut here. Putting it
in the denominator makes G2 harder and makes it honest: a structural query is
credited only for beating the best thing a sequence model could do without
binding anything.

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

Per (split condition × difficulty cell × size × seed), for the model and for
every query:

**Ground truth**

- accuracy at the `=>` position;
- pair-flip rate: the fraction of counterfactual pairs answered differently;
- pair-correct rate: the fraction answered correctly on **both** members.

**Imitation of the model**

- top-1 agreement with the model;
- total variation distance between the query's distribution and the model's,
  over the answer vocabulary;
- Spearman correlation of the two rankings over the answer vocabulary;
- **agreement conditioned on the model being wrong** — the sharp one. A query
  that matches the model only where the model is right has matched the task,
  not the model.

Chance level is stated beside every accuracy, and it is per difficulty cell
(`1 / facts_per_scene` for a uniform guess among present agents), never a
single global number.

## 7. The gate

Frozen thresholds are in `preregistration.md`. The shape:

**G0 — the dev families, once.** G1 is evaluated on the dev families first and
on the test families only if it passes there. Dev exists to be spent once, on
the question "did anything train at all", so that the test families are scored
under G1/G2 exactly one time. A dev failure stops the run; it does not license
a second grid.

**G1 — the instrument works.** The model must genuinely have the relation on
held-out families: its accuracy must exceed the best shortcut basis by a frozen
margin on **both** `novel_combination` and `novel_names`, and its pair-flip
rate must exceed a frozen floor. If G1 fails, the experiment reports that the
task was not learned at this grid and **stops**. It does not proceed to
explain a behaviour that does not exist.

**G2 — something was written down.** At least one structural query family must
recover a frozen fraction of the model's advantage over the best shortcut
basis,

    recovered = (query - best_shortcut) / (model - best_shortcut)

measured on the same families, the same cells, and the same examples. Reported
per cell as well as pooled.

### 7.1 The falsifier

Stated before the run, so the experiment can fail rather than merely finish.

The claim under test is: *the model's held-out advantage on this relation is
reproducible by an explicit target-blind query over the same prefix.*

It is falsified if G1 passes and G2 fails — the model demonstrably has the
relation on held-out families, every structural query recovers less than half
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

1. **This specification** and `preregistration.md`. No code, no run.
2. The generator and its tests: families, pairs, splits, difficulty grid, and a
   test that a counterfactual pair has an identical token multiset.
3. The training grid and the frozen model outputs of §4.1.
4. The query bases and the metrics of §6, read off the frozen outputs.
5. `findings.md`: the gate's verdict, per cell, including "undecided".

Each stops for approval. A delivery that reaches the end of its list and has
produced no measurement is a delivery that kept a ledger — the repository's own
recurring defect — and is reported as such.

## 11. Cost

An estimate, to be replaced by measurement, not to be quoted as one.

    corpus generation            400,000 training + 54,000 evaluation examples,
                                 host only, minutes
    training                     9 cells x 20,000 steps, models of 0.3M - 4M
                                 parameters at seq_len 512, batch 64
    frozen outputs               9 model cells x 27 evaluation cells x 1,000
                                 examples = 243,000 forward passes, one pass
                                 each, written once
    queries and metrics          host only, reads the frozen outputs

The training grid is the whole GPU cost and it is small by this repository's
standards — these are toy models, not a scale profile. The number that matters
for scheduling is not the total but the overlap: no run here may be in flight
while a timed device run is in flight in the sibling repository.

## 12. Open decisions, to be taken before delivery 2

Listed rather than defaulted, because a default taken silently is a
pre-registration violation waiting to be discovered. Three of the four were
taken on 2026-09-12, before any datum existed; the amendment log at the end of
`preregistration.md` records each one and its reasoning. Only the first is
still open, because it needs a run.

1. **Optimizer and schedule.** The pre-registration says "the library's own
   defaults, recorded with the run". Whether those defaults are appropriate for
   a 650-token vocabulary and a 2-layer model is not known and must be checked
   on a single cell before the grid is frozen in flight.
2. ~~**What dev is for.**~~ **Taken 2026-09-12:** dev carries G0 — G1 is
   checked there once, before any test family is scored.
3. ~~**`suffix_backoff`'s classification.**~~ **Taken 2026-09-12:** it is a
   shortcut and sits in the `best_shortcut` denominator. §5 carries the
   reasoning.
4. **Whether one task is enough.** The specification deliberately freezes one
   relation. If the first result is that `key_exact` recovers the advantage,
   the honest next question is whether it does so on a relation whose carrier
   is not a literal adjacency — and that is a second pre-registration, not an
   extension of this one.
