# Amendment to the vocabulary control — frozen before any control corpus exists

    preregistration_id: binding_recombination_vocabulary_control
    amendment_id:       binding_recombination_vocabulary_control_amendment
    frozen_on:          2026-09-12
    amends:             preregistration_vocabulary_control.md
    generated yet:      nothing

Three corrections and one consequence. The design of section 3 stands; what
changes is that one arm stops being conditional, every arm is put on one token
namespace, a fourth arm is added because otherwise the contrast has no matched
baseline, and one arm is renamed for what it actually measures.

---

## 1. Every control arm runs unconditionally

The original text ran `arm_reordered` only if `arm_swapped` failed to reverse
the asymmetry. That was wrong, and the reason is worth stating because it is a
logic error rather than a cost decision: a swap that reverses the direction
establishes that **vocabulary size is sufficient** to produce the asymmetry. It
establishes nothing about whether position **also** contributes, because the
two are not exclusive and both are present in every arm that keeps the `a r o`
order. Skipping the position arm would license "vocabulary size explains it"
and would never license "position does not".

`arm_balanced`, `arm_swapped` and `arm_reordered` all run. No arm's result
gates any other arm's execution.

## 2. One token namespace, identical output layer, in every arm

The original text let `arm_balanced` use 20 relations and 20 objects, which put
its vocabulary at 109 against 139 elsewhere. That changes the softmax width and
the parameter count -- the embedding is tied, so the output layer is
`vocab x dim` -- and a difference between arms could then be read as a
difference in output-space size rather than in balance.

Frozen: **one namespace for all arms.**

    PAD 0, BOS 1, SEP 2, QUERY 3, ARROW 4
    agents      64 slots at 5
    objects     64 slots at 69
    relations   64 slots at 133
    VOCAB_SIZE  197, in every arm

Each arm samples only its own pre-registered subset -- relation indices
`0..R-1` and object indices `0..O-1`. **Inactive role slots stay in the
vocabulary and are never sampled.** They are never a target and never an
answer, so their embedding and unembedding rows stay near initialisation and
the model learns to give them no mass; this is safe in a way the held-out
symbols of pre-registration A were not, and it is said out loud because that
distinction is what A got wrong.

The agent and object bases are unchanged from the existing corpus, so a token
id means the same thing in every arm. Only the relation region widens from 6
slots to 64.

U-full chance moves from `1/139` to `1/197` and every arm shares it. Every
number a gate or a diagnosis reads is in U-scene, where chance stays `1/F`.

## 3. A fourth arm, because the collected one cannot be the baseline

Requiring one namespace has a consequence the original text did not face: the
corpus already collected has `VOCAB_SIZE = 139` and therefore a different
output layer and parameter count from every arm above. It cannot serve as the
matched baseline for them. Without a baseline at 197 tokens in the `a r o`
order with 6 relations and 64 objects, `arm_reordered` would be compared
against a corpus differing in two things at once, which is the failure this
whole control exists to avoid.

Added: **`arm_observed_replicated`** -- 6 relations, 64 objects, `a r o` order,
on the common namespace. It is the baseline every other arm is read against,
and it is independently worth its GPU time because the asymmetry has been
observed exactly once and this replicates it under a changed vocabulary size.

    arm                       relations  objects  order   triples   vocab
    arm_observed_replicated        6        64    a r o    24,576     197
    arm_balanced                  20        20    a r o    25,600     197
    arm_swapped                   64         6    a r o    24,576     197
    arm_reordered                  6        64    a o r    24,576     197

The block rule `(agent + 7*relation + 13*object) mod 20` was checked over each
arm's whole triple space before this file was committed:

    arm_observed_replicated  train 0.8002  cal 0.0501  dev 0.0500  test 0.0997
    arm_balanced             train 0.8000  cal 0.0500  dev 0.0500  test 0.1000
    arm_swapped              train 0.8003  cal 0.0500  dev 0.0499  test 0.0997
    arm_reordered            train 0.8002  cal 0.0501  dev 0.0500  test 0.0997

with 1,226 to 1,280 dev-block triples per arm. The split survives every arm;
`arm_balanced` is exactly uniform because 64*20*20 divides by 20.

The arm already collected is kept, and is reported as the original observation
at `VOCAB_SIZE = 139`. It is not one of the four compared arms.

## 4. What `arm_reordered` actually measures

It writes every fact as `agent object relation` **and** the query as
`? o r =>`. So it moves the role order in both places at once, and what it
measures is the effect of the **global role order**, which includes but is not
limited to which token sits next to the arrow.

It therefore cannot say "query recency did it" on its own. A full separation
needs two axes -- fact order and query order, four combinations -- and that is
named here as the experiment that follows if this one implicates order at all.
Whatever this arm shows is reported as a role-order effect and never as a query
recency effect.

## 5. Reporting

Every seed is reported separately, per arm and per cell. **No mechanism claim
is made from a pooled average.** The finding under test is a per-model
asymmetry whose informative feature is that it disappears in the two models
that failed to train; a pooled mean would hide exactly that.

The learning rate is recalibrated per arm by `preregistration_d.md` section 5's
frozen rule, unchanged. G1 is reported per arm and gates nothing. The test
split of every arm stays closed.

## 6. One implementation consequence, recorded now

The generator's symbol floor asserts that every symbol clears a training count.
With inactive role slots in the namespace, that assertion must run over the
arm's **active** symbols only; an inactive slot has a count of zero by design
and is not a leak. Any other reading of the floor would stop every arm before
it generated a line.

`code/corpus.py` is edited to take the role vocabulary sizes and the fact order
from the generator config rather than from module constants. The already-frozen
corpus is protected by regeneration rather than by leaving the file untouched:
after the edit the original is regenerated at full size and its five SHA-256
sums are checked against the table in `preregistration_d_amendment.md`. A
mismatch is a failed refactor and stops the control before it starts.
