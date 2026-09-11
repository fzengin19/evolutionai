"""The metric code, checked against distributions whose answer is known.

A frozen-output pipeline fails silently: read the wrong row, restrict to the
wrong universe, or key a pair wrongly, and every number still looks like a
plausible accuracy. So the two extremes are asserted -- a distribution that is
always right, and one that is always the first fact's agent -- and the second
is cross-checked against the shortcut implementation, which computes the same
quantity by an entirely different route.

No model is loaded here.
"""
from __future__ import annotations

import json
import itertools

import pytest

pytest.importorskip("torch", reason="measure.py builds on the library's torch stack")

import numpy as np


@pytest.fixture(scope="module")
def dev_slice(corpus_dir):
    with open(corpus_dir / "dev.jsonl") as handle:
        return [json.loads(line) for line in itertools.islice(handle, 4_000)]


def _point_mass(records, token_of):
    from binding_microscope import corpus as C

    probs = np.full((len(records), C.VOCAB_SIZE), 1e-9, dtype=np.float32)
    for at, record in enumerate(records):
        probs[at, token_of(record)] = 1.0
    return probs / probs.sum(axis=1, keepdims=True)


@pytest.mark.integration
def test_a_perfect_distribution_scores_perfectly(dev_slice):
    from binding_microscope import measure

    probs = _point_mass(dev_slice, lambda r: r["target"])
    per_cell = measure.model_metrics(probs, dev_slice)
    assert per_cell, "no cell was measured"
    for name, entry in per_cell.items():
        assert entry["u_scene_accuracy"] == pytest.approx(1.0), name
        assert entry["u_full_top1"] == pytest.approx(1.0), name
        assert entry["u_full_mean_rank"] == pytest.approx(1.0), name
        assert entry["pair_flip"] == pytest.approx(1.0), name
        assert entry["pair_correct"] == pytest.approx(1.0), name


@pytest.mark.integration
def test_a_first_fact_distribution_scores_what_the_position_shortcut_scores(
    dev_slice, shortcuts
):
    from binding_microscope import corpus as C
    from binding_microscope import measure

    probs = _point_mass(dev_slice, lambda r: C.agent_token(r["facts"][0][0]))
    per_cell = measure.model_metrics(probs, dev_slice)
    by_shortcut = measure.shortcut_metrics(dev_slice, shortcuts.TrainingTables())

    for name, entry in per_cell.items():
        assert entry["u_scene_accuracy"] == pytest.approx(
            by_shortcut[name]["position"]), (
            f"{name}: the frozen-output path and the query path disagree"
        )


@pytest.mark.integration
def test_the_scene_view_is_a_renormalised_restriction(dev_slice):
    from binding_microscope import measure
    from binding_microscope import stream as stream_mod

    rng = np.random.default_rng(0)
    from binding_microscope import corpus as C

    for record in dev_slice[:50]:
        row = rng.random(C.VOCAB_SIZE).astype(np.float32)
        row /= row.sum()
        agents = stream_mod.scene_agent_tokens(record)
        view = measure._scene_view(row, agents)
        assert view.sum() == pytest.approx(1.0)
        assert len(view) == record["facts_per_scene"]
        ratio = view / np.asarray([row[t] for t in agents], dtype=np.float64)
        assert np.allclose(ratio, ratio[0]), "the restriction is not a pure renormalisation"
