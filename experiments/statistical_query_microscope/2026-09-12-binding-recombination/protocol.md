# Protocol — binding and recombination microscope

**Status: specification only.** No code and no GPU run belongs to this
delivery. The next delivery may write code; it may not change a number in
`preregistration_c.md` to do it.

The frozen numbers are in **`preregistration_d.md`**, with
`preregistration_d_amendment.md` freezing the uniform training difficulty mix
and the corpus hashes before any model existed. D changes no design
decision of C — it corrects two formulas, names the training objects the loop
actually requires, and bounds the generator's donor search. A, B and C are kept
unmodified beside it, each marked superseded, because each carried a defect
worth being able to read and nothing was ever collected under any of them:

- **A** held out atomic *symbols*, whose embedding and unembedding rows would
  never have been trained. Its headline condition would have failed for a
  reason unrelated to the relation.
- **B** made `key_exact` the subject of the gate. `key_exact` reads the
  generator's answer — the queried key occurs in exactly one fact — so its
  accuracy is 1.0 by construction. The truth gate was a tautology and the
  falsifier could not fire.
- **C** used `1/(F-1)` as the chance floor for model-wrong agreement, which is
  the floor for a metric that conditions the query on being wrong and this one
  does not; and asserted a padding identity that only holds when every example
  has the same token count, which here they do not.

---

## 1. The question

A learned sequence model can solve tasks whose mechanism nobody has written
down. This experiment asks whether one such mechanism can be written down —
on a task where the answer is already known, so that "written down correctly"
is checkable rather than plausible.

> On a synthetic corpus carrying a known binding relation, does a small learned
> language model acquire the relation on held-out triples; and if it does, is
> its **error structure** reproducible by a simple, explicit, target-blind
> query — better than by the shortcut controls?

The second half is the experiment, and the first draft of this file had the
emphasis in the wrong place. Asking whether a query can get the *right answer*
is not a question here: an exact two-field key lookup answers a task defined by
an exact two-field key, and that is arithmetic, not a finding. It is used as
this experiment's **oracle** — if it is not perfect, the apparatus is broken.

The learned model, however, is not perfect. It has a characteristic pattern of
failure: where it loses the binding, what it falls back to, how its confidence
moves under an intervention. Whether any simple written-down query reproduces
**that** is genuinely open, and it can come out no.

    ground truth   reported for every query, gates nothing
    imitation      the falsifiable claim, and the only gate that can fail
                   for an interesting reason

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

#### The swap has to keep both members legal

Swapping two agents inside the scene moves **both** affected triples to
different blocks, because the block rule reads the agent index. So the scene is
**constructed** to admit a legal donor rather than swapped and then checked:
the swapped queried triple must stay in the same split block as the original,
and the donor's new triple must land in the train block. A scene admitting no
legal donor is rejected and regenerated, and the rejection rate is recorded —
a rate far from what the block arithmetic predicts is itself a defect signal.
`preregistration_c.md` §4.1 carries the two conditions; §4.2 carries the pair
test, which checks five things and not only the token multiset.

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
arithmetic rule with no seed in it (`preregistration_c.md` §3) into train,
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

Frozen in `preregistration_c.md` §5 and crossed with the split conditions:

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

The grid is **model size × seed**, frozen in `preregistration_c.md` §8, with the training objects named in `preregistration_d.md` §3. Size is on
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
`preregistration_c.md` §9 freezes each one completely: what it selects, the
tie-break, and what it does when nothing matches. There is **no smoothing
constant**: selection queries put uniform mass on the selected set and zero
elsewhere. Total variation is defined with zeros and Spearman is defined with
average ranks, so the constant B carried was a behaviour parameter nobody had a
reason for, moving every imitation number. KL and perplexity are deliberately
not used between a query and the model, because those are the metrics that
would have forced one back in.

**Shortcut bases** — predictors that do not use the binding: `presence`,
`marginal`, `recency`, `position`, `suffix_backoff`. Their per-cell accuracy
maximum is `best_shortcut`, the denominator of the instrument gate.

**The oracle** — `key_exact`, the fact whose relation *and* object match. By the
generator's own constraints its selection set is a singleton and it is the
answer, so its accuracy and pair-flip rate are 1.0 **by construction**. It is
not a candidate for any gate; it is the apparatus check. If it is not perfect,
the generator or the scorer is broken and the run stops.

**Structural candidates** — the imitation side:

| id | selects |
|---|---|
| `key_relation` | the agents of every fact whose relation matches |
| `key_object` | the agents of every fact whose object matches |
| `key_window_1` | as `key_exact`, searching back at most 1 fact |
| `key_window_2` | at most 2 facts |
| `key_window_3` | at most 3 facts |

The three windowed queries were added at design time, before any datum, and the
reason is recorded because it is the kind of thing that looks like fitting if
it is not: once `key_exact` is demoted to an oracle, the candidate list has
nothing left that can *degrade*. A query that is always right agrees with the
model on none of the examples the model gets wrong; the two single-field
queries are capped at one half by the distractor structure. A bounded-search key
lookup is the natural target-blind family that fails the way a finite-context
model fails, and `distance` is already a pre-registered axis of this
experiment — so the family is nominated by the design, not by a result.
Windows are `{1, 2, 3}` against distances `{0, 2, 5}`, fixed now, never tuned.

Outside its window the key is not found and the query returns the empty-match
distribution, uniform over U-scene. None of the five is perfect by
construction; each one's accuracy is an empirical number.

`suffix_backoff` sits with the shortcuts, and the reason is worth writing down
because the first draft had it the other way. A suffix model predicts **what
followed** the longest matching suffix. The prefix ends `? r1 o7 =>`; the
earlier occurrence of `r1 o7` is followed by `;`, not by the agent. Getting the
agent requires reading what **preceded** the key — a key-to-value lookup, not a
continuation. It does not use the binding, which is the definition of a
shortcut here.

The list may be **extended** only by a controlled intervention that nominates a
new carrier, recorded with that intervention and the date.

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

Frozen thresholds are in `preregistration_c.md` §10. The shape, and the reason
for each:

**G0 — the apparatus.** `key_exact` must have accuracy 1.0, pair-flip 1.0 and
zero empty matches, and `recency` must score 1.0 at `distance = 0`. All four are
arithmetic, which is exactly why they detect a broken generator or a broken
scorer. None of them is a result and none is ever reported as one.

**G1 — the instrument works.** On dev first; test is opened only if dev passes.
The model's U-scene accuracy must exceed the best shortcut by a frozen margin
and its pair-flip rate must clear a frozen floor, for two of three seeds at at
least one size. If G1 fails at every size the experiment stops and reports that
the task was not learned at this grid. It does not proceed to explain a
behaviour that does not exist.

**G2-imitation — the experiment.** Two shortcut baselines chosen on **dev** and
frozen by identity before a single test example is scored: `shortcut_tv`, the
shortcut closest to the model in total variation, and `shortcut_agree`, the
shortcut that best matches the model's top-1 where the model is wrong. They are
chosen separately because they answer different questions, and conflating them
with the accuracy baseline was an earlier draft's mistake. One identity per
`(size, seed)`, pooled over cells: a baseline chosen per cell is a free
parameter with eight values.

A structural candidate passes only if it halves the total variation distance to
the model relative to `shortcut_tv`, **and** beats `shortcut_agree` on
model-wrong agreement by a frozen margin, **and** beats chance
at `1/F` by a frozen margin — the model's top-1 on a model-wrong example is one
specific agent among the `F` present, and an independent uniform query matches
it with probability `1/F` — **and** the cell has at least 200 model-wrong
examples. Below that count the cell reports `n/a` and never a pass:
a gate a small denominator can satisfy is not a gate.

### 7.0 Ground truth is reported and gates nothing

Accuracy, pair-flip and pair-correct are reported in U-scene for the model and
every query, per cell. They describe the population. They are not a gate,
because the only query guaranteed to top that table is the oracle, and an
oracle topping a table is not a discovery.

### 7.1 The falsifier

Stated before the run, so the experiment can fail rather than merely finish.

The claim under test is: *the model's error structure on this relation is
reproducible by a simple target-blind query.*

It is **falsified** if G0 and G1 pass and no structural candidate meets
G2-imitation with separated bootstrap intervals. That is a real result and is
reported as one: on this task, at this grid, none of `key_relation`,
`key_object` or `key_window_{1,2,3}` describes what the model does where it
fails. It says nothing about queries nobody wrote.

It is **not** falsified by G1 failing. That says the instrument did not work,
and the experiment stops without a claim in either direction.

A candidate may top the ground-truth table and still fail G2-imitation — it
solved the task without explaining the model. That outcome is explicitly
allowed and explicitly reported, which is the whole reason the two are kept
apart.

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

1. **This specification**, `preregistration_c.md` and `preregistration_d.md`.
   No code, no run.
2. The generator and its tests: the block rule, the donor-constrained pair
   construction, the difficulty grid, the padding and loss-mask test of
   `preregistration_d.md` §2, the five-check pair test, the bounded donor
   search, the leakage suite and the manifest hash. The six tests of
   `preregistration_d.md` §8 must be green. **No model is trained in this
   delivery.**
3. The optimizer calibration, the training grid, and the frozen model outputs
   of §4.2.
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

Taken 2026-09-12, before any datum existed, across three pre-registrations. The
full change logs are `preregistration_b.md` §11 and `preregistration_c.md` §12.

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
11. **Dev is spent once**, on the instrument gate — and, separately, on
    choosing the two imitation baselines by identity before test is opened.
12. **`key_exact` is the apparatus oracle, not a candidate.** It reads the
    generator's answer; its accuracy is 1.0 by construction. Ground truth is
    reported and gates nothing.
13. **`key_window_{1,2,3}` are the imitation candidates**, added at design time
    and nominated by the `distance` axis, because a query that cannot degrade
    cannot imitate a model that does.
14. **The imitation baselines are chosen separately from the accuracy
    baseline** — lowest TV and highest model-wrong agreement, frozen by
    identity on dev.
15. **No smoothing constant.** Natural distributions, average-rank ties, and no
    KL or perplexity between a query and the model.
16. **Padding and the loss mask are specified**, with a test binding
    padded-batch loss to unpadded per-example loss.
17. **The counterfactual swap is block-constrained by construction**, with the
    rejection rate recorded, and the pair test checks five things. The donor
    search is a bounded ordered enumeration, so generation is reproducible from
    the seed alone.
18. **The chance floor for model-wrong agreement is `1/F`**, not `1/(F-1)`.
19. **The padding invariant is token-weighted**, not a mean of means.
20. **Every training object is named with its arguments** — `TrainLoopImpl`
    requires four collaborators and provides no defaults for them.

**Still open, because it needs a run this delivery may not make:** nothing in
the scientific contract. The remaining unknown is whether the calibration grid
of `preregistration_c.md` §5, with `preregistration_d.md` §3's objects, finds
a setting that trains at all. If neither
learning rate does, that is the first reportable result and it is a fact about
the grid, not a licence to widen it without a new pre-registration.
