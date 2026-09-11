# Statistical query microscope

A learned sequence model is used here as an **instrument**, never as the
mechanism to be copied. The topic asks one question:

> On a synthetic task whose relation is exactly known, can a small, explicit,
> target-blind statistical query reproduce a learned model's held-out
> behaviour?

The learned model supplies two things and nothing else: proof that the task is
learnable at all, and a behavioural target to be matched. Its weights,
attention maps, hidden states and architecture are not explanations, and no
picture of them is ever the result.

This topic exists under a recorded, user-approved narrow exception to the
repository's single-purpose scope (`CLAUDE.md`, "TEK AMAÇ"). It uses only the
public `evolutionai` model, training loop, evaluator, checkpoint and
determinism components, imports nothing from another experiment, and changes
nothing in the `evolutionai/` package.
