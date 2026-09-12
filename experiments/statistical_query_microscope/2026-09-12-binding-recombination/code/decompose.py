"""The candidate-logit decomposition of `preregistration_decomposition.md`.

Reads checkpoints that already exist and takes the 2x2 the generator fixes:
every scene has one agent matching both halves of the query (T), one matching
the object only (O), one matching the relation only (R), and `F - 3` matching
neither (N). Accuracy cannot separate additive matching from conjunction --
both put T on top -- and the term that can is `T - O - R + N`, which nothing in
this lane had measured.

Raw logits, never the softmax: `measure.freeze` normalises over the vocabulary
and `_scene_view` renormalises over the scene, and in a renormalised
distribution the four cells are coupled by the normaliser. Every contrast here
has coefficients summing to zero, so a logit row's arbitrary additive constant
cancels -- which `test_decompose.py` asserts rather than assumes.

No training, no corpus, no optimizer. This module opens files.
"""

from __future__ import annotations

import collections

import numpy as np
import torch

from . import candidates
from . import stream as stream_mod

PREREGISTRATION_ID = "binding_recombination_decomposition"

# Section 6: the trajectory delivery's five, plus the grid's own end of
# training, which closes the 5,000-to-20,000 gap that delivery named.
CHECKPOINT_STEPS = (100, 400, 1000, 2000, 5000, 20000)
GRID_STEP = 20_000
# Section 5, frozen: B, the interval, and the seed the index matrix is drawn
# from so a band at step 400 and one at step 5,000 are comparable.
BOOTSTRAP = 10_000
INTERVAL = (2.5, 97.5)
BOOTSTRAP_SEED = 20260912
# Section 4: below this a scene has no spread to divide by and is excluded
# from the scaled form only, and counted.
SD_FLOOR = 1e-6
CONTRASTS = ("object_effect", "relation_effect", "interaction", "margin")
SCORING_BATCH = 256


def answer_logits(net, probe_set, device: str) -> np.ndarray:
    """The raw logit row at the answer position, one row per record.

    The same read as `measure.freeze` with the softmax removed. Section 3.
    """
    rows = np.asarray([stream_mod.target_row(r) for r in probe_set.records])
    width = int(net.lm_head.weight.shape[0])
    out = np.empty((len(probe_set), width), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for start in range(0, len(probe_set), SCORING_BATCH):
            stop = min(start + SCORING_BATCH, len(probe_set))
            x = torch.as_tensor(np.asarray(probe_set.x[start:stop]),
                                device=device, dtype=torch.long)
            logits = net(x)
            picked = logits[torch.arange(stop - start, device=device),
                            torch.as_tensor(rows[start:stop], device=device)]
            out[start:stop] = picked.float().cpu().numpy()
    return out


def classify(record) -> tuple[int, int, int, list]:
    """`(truth, object_only, relation_only, neither)` as vocabulary tokens.

    The generator gives exactly one distractor of each kind, so the first three
    are single agents and the fourth is the rest of the scene. A scene that
    does not partition this way is a broken generator invariant and raises
    rather than being averaged over.
    """
    agents = [fact[0] for fact in record["facts"]]
    tokens = stream_mod.scene_agent_tokens(record)
    truth = record["queried"][0]
    by_relation, by_object = candidates.distractors(record)
    if by_relation is None or by_object is None:
        raise ValueError(f"scene {record.get('pair_id')} has no unique half-match pair")
    named = {truth, by_relation, by_object}
    if len(named) != 3:
        raise ValueError(f"scene {record.get('pair_id')}: T, O and R are not distinct")
    at = {agent: token for agent, token in zip(agents, tokens)}
    neither = [token for agent, token in zip(agents, tokens) if agent not in named]
    if len(neither) != len(agents) - 3:
        raise ValueError(f"scene {record.get('pair_id')}: the four classes do not partition")
    return at[truth], at[by_object], at[by_relation], neither


def cells(logits: np.ndarray, records) -> dict:
    """Per scene: the four cells, both N definitions, and the scene's spread."""
    n = len(records)
    out = {key: np.empty(n, dtype=np.float64)
           for key in ("t", "o", "r", "n_mean", "n_max", "sd")}
    shapes = np.empty(n, dtype=object)
    for at, record in enumerate(records):
        truth, obj, rel, neither = classify(record)
        row = logits[at]
        out["t"][at] = row[truth]
        out["o"][at] = row[obj]
        out["r"][at] = row[rel]
        out["n_mean"][at] = float(np.mean([row[token] for token in neither]))
        out["n_max"][at] = float(np.max([row[token] for token in neither]))
        scene = [row[token] for token in stream_mod.scene_agent_tokens(record)]
        out["sd"][at] = float(np.std(scene))
        shapes[at] = f"F{record['facts_per_scene']}/d{record['distance']}"
    out["shape"] = shapes
    return out


def contrasts(cell: dict, *, n_key: str = "n_mean") -> dict:
    """Section 3's four, per scene. Every one has coefficients summing to zero."""
    t, o, r, n = cell["t"], cell["o"], cell["r"], cell[n_key]
    return {
        "object_effect": o - n,
        "relation_effect": r - n,
        "interaction": t - o - r + n,
        "margin": t - np.maximum(o, r),
    }


def scaled(values: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, int]:
    """Section 4: divided by the scene's own spread, with the floor excluded."""
    keep = sd > SD_FLOOR
    return values[keep] / sd[keep], int((~keep).sum())


def bootstrap_index(n: int, *, rng=None) -> np.ndarray:
    """One index matrix, drawn once and reused at every checkpoint (section 5)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED) if rng is None else rng
    return rng.integers(0, n, size=(BOOTSTRAP, n), dtype=np.int32)


class Indices:
    """The seeded index matrices, one per population size, made once.

    The scaled form drops scenes below the sd floor, so it is a smaller
    population and cannot share the full-size matrix -- reusing it modulo the
    new size would resample a different set and quietly break the pairing the
    pre-registration asks for. A second matrix is drawn for that size from the
    same seeded generator, and every checkpoint of the same size reuses it, so
    pairing across checkpoints holds within each population.
    """

    def __init__(self, seed: int = BOOTSTRAP_SEED):
        self._rng = np.random.default_rng(seed)
        self._by_size: dict = {}

    def of(self, n: int) -> np.ndarray:
        if n not in self._by_size:
            self._by_size[n] = bootstrap_index(n, rng=self._rng)
        return self._by_size[n]


def interval(values: np.ndarray, index: np.ndarray) -> dict:
    """Paired bootstrap of the mean, and section 5's verdict.

    An interval covering zero is `inconclusive`. It is NOT evidence that the
    contrast is zero: that would need an equivalence margin, and the
    pre-registration declares none.
    """
    if values.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "verdict": "n/a"}
    if index.shape[1] != values.size:
        raise ValueError(
            f"the index matrix is for {index.shape[1]} scenes and the values are "
            f"{values.size}; a resized matrix is a different population")
    means = values[index].mean(axis=1)
    lo, hi = (float(v) for v in np.percentile(means, INTERVAL))
    if lo > 0.0:
        verdict = "positive"
    elif hi < 0.0:
        verdict = "negative"
    else:
        verdict = "inconclusive"
    return {"n": int(values.size), "mean": float(values.mean()),
            "lo": lo, "hi": hi, "verdict": verdict}


def decompose(logits: np.ndarray, records, indices) -> dict:
    """One checkpoint, one probe set: pooled with intervals, per shape as means."""
    cell = cells(logits, records)
    out = {"pooled": {}, "by_shape": {}, "scenes": len(records)}
    for n_key, label in (("n_mean", "mean"), ("n_max", "max")):
        raw = contrasts(cell, n_key=n_key)
        for name, values in raw.items():
            by_sd, dropped = scaled(values, cell["sd"])
            out["pooled"][f"{name}|N={label}|raw"] = interval(
                values, indices.of(values.size))
            entry = interval(by_sd, indices.of(by_sd.size)) if by_sd.size else {
                "n": 0, "mean": None, "lo": None, "hi": None, "verdict": "n/a"}
            entry["scenes_below_sd_floor"] = dropped
            out["pooled"][f"{name}|N={label}|scaled"] = entry
    primary = contrasts(cell, n_key="n_mean")
    for shape in sorted(set(cell["shape"])):
        pick = cell["shape"] == shape
        out["by_shape"][shape] = {
            "n": int(pick.sum()),
            **{name: float(values[pick].mean()) for name, values in primary.items()},
        }
    return out


def stability(pooled: dict) -> dict:
    """Section 2 and 4: a conclusion that moves between mean-N and max-N, or
    between raw and scaled, is unstable and is reported as such rather than
    taken from whichever form is larger."""
    out = {}
    for name in CONTRASTS:
        verdicts = {f"N={n}|{form}": pooled[f"{name}|N={n}|{form}"]["verdict"]
                    for n in ("mean", "max") for form in ("raw", "scaled")}
        agree = len(set(verdicts.values())) == 1
        out[name] = {"verdicts": verdicts, "stable": agree,
                     "reported": verdicts["N=mean|raw"] if agree else "unstable"}
    return out


def first_clearing(steps: list, verdict_at) -> dict:
    """The step at which a contrast's interval first clears zero, per section 6.

    `None` means it never cleared inside the probed window, which is not the
    same as clearing at the last step and is not written as one.
    """
    out = {}
    for name in CONTRASTS:
        cleared = next((step for step in steps
                        if verdict_at(step, name) in ("positive", "negative")), None)
        out[name] = cleared
    return out


__all__ = ["answer_logits", "classify", "cells", "contrasts", "scaled",
           "bootstrap_index", "Indices", "interval", "decompose", "stability",
           "first_clearing", "CHECKPOINT_STEPS", "CONTRASTS"]
