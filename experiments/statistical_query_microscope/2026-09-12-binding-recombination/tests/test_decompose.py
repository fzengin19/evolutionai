"""The decomposition's contract, in the parts that would produce a plausible
number rather than an error.

The load-bearing test is `the_interaction_separates_additive_from_conjunctive`:
if that instrument cannot tell the two rules apart on data where the rule is
known, nothing it says about a real model means anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from binding_microscope import decompose


def _scene(facts_per_scene=6, distance=2, pair_id=0):
    """One scene whose 2x2 is written by hand: agent 0 matches both, agent 1
    the object only, agent 2 the relation only, the rest neither."""
    relation, obj = 3, 7
    facts = [(0, relation, obj), (1, 99, obj), (2, relation, 99)]
    facts += [(a, 50 + a, 60 + a) for a in range(3, facts_per_scene)]
    return {
        "condition": "novel_combination", "facts_per_scene": facts_per_scene,
        "distance": distance, "pair_id": pair_id, "member": 0,
        "facts": [list(f) for f in facts], "queried": [0, relation, obj],
        "target": 0, "target_position": 21, "tokens": [1, 2, 3],
    }


def _logits(records, rule, vocab=200, rng=None):
    """Build a logit matrix from a known scoring rule over (rel, obj) matches."""
    rng = np.random.default_rng(0) if rng is None else rng
    from binding_microscope import stream as stream_mod
    out = rng.normal(0.0, 0.01, size=(len(records), vocab)).astype(np.float32)
    for at, record in enumerate(records):
        _, relation, obj = record["queried"]
        tokens = stream_mod.scene_agent_tokens(record)
        for (agent, r, o), token in zip(record["facts"], tokens):
            out[at, token] += rule(r == relation, o == obj)
    return out


# --- the load-bearing one ------------------------------------------------------

def test_the_interaction_separates_additive_from_conjunctive():
    records = [_scene(pair_id=i) for i in range(400)]
    additive = _logits(records, lambda rel, obj: 1.5 * rel + 2.5 * obj)
    conjunctive = _logits(records, lambda rel, obj: 1.5 * rel + 2.5 * obj + 3.0 * (rel and obj))

    flat = decompose.contrasts(decompose.cells(additive, records))
    bound = decompose.contrasts(decompose.cells(conjunctive, records))

    assert flat["interaction"].mean() == pytest.approx(0.0, abs=0.02)
    assert bound["interaction"].mean() == pytest.approx(3.0, abs=0.02)
    # the main effects must NOT move when the interaction is added
    for name in ("object_effect", "relation_effect"):
        assert flat[name].mean() == pytest.approx(bound[name].mean(), abs=0.02)


def test_the_main_effects_recover_the_rule_they_were_built_from():
    records = [_scene(pair_id=i) for i in range(400)]
    logits = _logits(records, lambda rel, obj: 1.5 * rel + 2.5 * obj)
    got = decompose.contrasts(decompose.cells(logits, records))
    assert got["relation_effect"].mean() == pytest.approx(1.5, abs=0.02)
    assert got["object_effect"].mean() == pytest.approx(2.5, abs=0.02)


def test_a_single_cue_rule_shows_one_effect_and_no_interaction():
    records = [_scene(pair_id=i) for i in range(400)]
    logits = _logits(records, lambda rel, obj: 4.0 * obj)
    got = decompose.contrasts(decompose.cells(logits, records))
    assert got["object_effect"].mean() == pytest.approx(4.0, abs=0.02)
    assert got["relation_effect"].mean() == pytest.approx(0.0, abs=0.02)
    assert got["interaction"].mean() == pytest.approx(0.0, abs=0.02)


# --- section 3: the arbitrary logit constant ----------------------------------

def test_every_contrast_is_invariant_to_the_rows_additive_constant():
    records = [_scene(pair_id=i) for i in range(50)]
    logits = _logits(records, lambda rel, obj: 1.5 * rel + 2.5 * obj + 3.0 * (rel and obj))
    shifted = logits + np.arange(len(records), dtype=np.float32)[:, None] * 7.0
    before = decompose.contrasts(decompose.cells(logits, records))
    after = decompose.contrasts(decompose.cells(shifted, records))
    for name in decompose.CONTRASTS:
        assert np.allclose(before[name], after[name], atol=1e-4), name


# --- section 2: the four classes partition the scene ---------------------------

@pytest.mark.parametrize("facts_per_scene", [4, 6, 8])
def test_the_four_classes_partition_the_scene(facts_per_scene):
    from binding_microscope import stream as stream_mod
    record = _scene(facts_per_scene=facts_per_scene)
    truth, obj, rel, neither = decompose.classify(record)
    tokens = stream_mod.scene_agent_tokens(record)
    assert len({truth, obj, rel}) == 3
    assert len(neither) == facts_per_scene - 3
    assert sorted([truth, obj, rel] + neither) == sorted(tokens)


def test_a_scene_without_a_unique_half_match_pair_raises():
    record = _scene()
    record["facts"].append([9, record["queried"][1], 99])  # a second relation-only
    record["facts_per_scene"] = len(record["facts"])
    with pytest.raises(ValueError):
        decompose.classify(record)


# --- section 4: the scaled form ------------------------------------------------

def test_the_scaled_form_divides_by_the_scenes_own_spread():
    records = [_scene(pair_id=i) for i in range(20)]
    logits = _logits(records, lambda rel, obj: 1.5 * rel + 2.5 * obj)
    cell = decompose.cells(logits, records)
    values = decompose.contrasts(cell)["object_effect"]
    by_sd, dropped = decompose.scaled(values, cell["sd"])
    assert dropped == 0
    assert np.allclose(by_sd, values / cell["sd"])


def test_a_scene_with_no_spread_is_dropped_from_the_scaled_form_and_counted():
    values = np.array([1.0, 2.0, 3.0])
    sd = np.array([1.0, 0.0, 2.0])
    by_sd, dropped = decompose.scaled(values, sd)
    assert dropped == 1
    assert by_sd.size == 2


# --- section 5: the decision rule ----------------------------------------------

def test_an_interval_covering_zero_is_inconclusive_and_not_zero():
    rng = np.random.default_rng(1)
    values = rng.normal(0.0, 1.0, size=500)
    got = decompose.interval(values, decompose.bootstrap_index(500))
    assert got["verdict"] == "inconclusive"
    assert got["lo"] < 0.0 < got["hi"]


def test_a_clearly_positive_contrast_reads_positive():
    rng = np.random.default_rng(2)
    got = decompose.interval(rng.normal(3.0, 1.0, size=500),
                             decompose.bootstrap_index(500))
    assert got["verdict"] == "positive"
    assert got["lo"] > 0.0


def test_a_clearly_negative_contrast_reads_negative():
    rng = np.random.default_rng(3)
    got = decompose.interval(rng.normal(-3.0, 1.0, size=500),
                             decompose.bootstrap_index(500))
    assert got["verdict"] == "negative"


def test_an_index_matrix_of_the_wrong_population_is_refused():
    """Reusing a matrix modulo a new size resamples a different population and
    would break the pairing the pre-registration asks for."""
    with pytest.raises(ValueError, match="different population"):
        decompose.interval(np.ones(400), decompose.bootstrap_index(500))


def test_the_same_matrix_is_reused_across_checkpoints_of_one_population():
    indices = decompose.Indices()
    first, second = indices.of(300), indices.of(300)
    assert first is second
    assert indices.of(280) is not first


def test_indices_are_reproducible_from_the_frozen_seed():
    assert np.array_equal(decompose.Indices().of(100), decompose.Indices().of(100))


# --- stability and the first-clearing step ------------------------------------

def _pooled(verdict):
    return {f"{name}|N={n}|{form}": {"verdict": verdict}
            for name in decompose.CONTRASTS
            for n in ("mean", "max") for form in ("raw", "scaled")}


def test_agreeing_forms_report_the_verdict():
    got = decompose.stability(_pooled("positive"))
    assert got["interaction"]["stable"] is True
    assert got["interaction"]["reported"] == "positive"


def test_a_verdict_that_moves_between_forms_reports_unstable():
    pooled = _pooled("positive")
    pooled["interaction|N=max|raw"] = {"verdict": "inconclusive"}
    got = decompose.stability(pooled)
    assert got["interaction"]["stable"] is False
    assert got["interaction"]["reported"] == "unstable"
    assert got["margin"]["reported"] == "positive", "one contrast does not infect another"


def test_first_clearing_is_none_when_it_never_clears():
    verdicts = {100: "inconclusive", 400: "inconclusive"}
    got = decompose.first_clearing([100, 400], lambda s, c: verdicts[s])
    assert got["interaction"] is None


def test_first_clearing_reports_the_earliest_cleared_step():
    verdicts = {100: "inconclusive", 400: "n/a", 1000: "positive", 2000: "positive"}
    got = decompose.first_clearing([100, 400, 1000, 2000], lambda s, c: verdicts[s])
    assert got["interaction"] == 1000
