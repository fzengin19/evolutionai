"""Phase B-0: the first gate, on the real device with the real components.

Protocol phase B-0 and hard rule H13. This fixture is SHORT, not simulated:
a real `MindNetwork`, a real `TrainLoopImpl` over the real token corpus, a
real optimizer, and the real `GrowthControllerImpl` running two rounds with a
stub campaign. Between rounds the live chain context is resolved and a row is
built through this line's own builder and round-tripped through its own
validator.

It de-risks three things at once:

* the ROW CONTRACT -- a row this line writes satisfies its own validator and
  carries everything the offline analysis tooling looks for (the frozen
  expectation in `frozen_expectations/`);
* the CONTEXT-FRESHNESS TRAP -- two consecutive rounds must differ in exactly
  the fields that advance with training and agree on everything that only a
  commit may change. A module-level test would pass while a live pipeline
  stayed frozen, which is precisely how the original failure went unnoticed,
  so the comparison is made on rows produced by the real loop;
* the CHAIN CONTEXT resolving live rather than at construction time.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="protocol H13: this pipeline is GPU-shaped and is not validated on a CPU stand-in",
)

from evolutionai.core.interfaces.growth import SaturationDetector  # noqa: E402
from evolutionai.core.interfaces.lego_recipe import LegoRecipe  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.model.network import MindNetwork  # noqa: E402
from evolutionai.orchestration.wiring import build_graph, build_train_loop  # noqa: E402
from evolutionai.training.grad_guard import NaNGuardImpl  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.adamw import AdamWFactory  # noqa: E402
from evolutionai.training.schedule.wsd import Wsd  # noqa: E402

from frozen_expectations import analyzer_row_expectation as expectation  # noqa: E402
from scale1_line.chain_context import (  # noqa: E402
    ROUND_INVARIANT_FIELDS,
    ROUND_VARYING_FIELDS,
    ChainContextResolver,
    context_delta,
)
from scale1_line.lanes import Lane  # noqa: E402
from scale1_line.ledger import Ledger  # noqa: E402
from scale1_line.cost_model import (  # noqa: E402
    as_cost_block,
    build as build_cost_model,
)
from scale1_line.row_builder import RowBuilder  # noqa: E402
from scale1_line.row_contract import Horizon, validate_row  # noqa: E402
from scale1_line.sampling import seeded_uniform_draw  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
DEV_TOKENS = REPO_ROOT / "data" / "dev.bin"

# Deliberately small. The gate proves the WIRING is right, not that the model
# learns; two rounds of two steps is enough for the counters to move and is
# over in seconds on the real device.
VOCAB_SIZE = 26_112
SEQ_LEN = 128
DIM = 64
N_HEADS = 2
BATCH_SIZE = 4
STEPS_PER_ROUND = 2
ROUNDS = 2


class NeverGrowDetector(SaturationDetector):
    """A stop policy that never fires.

    Injected through the engine's OWN detector seam rather than by patching
    anything: the gate is about the row contract and the context, and a growth
    event inside it would change the invariant fields it is asserting on. This
    is the sanctioned way to vary engine behaviour from an experiment.
    """

    def should_grow(self, *, history) -> bool:  # noqa: ANN001
        return False


class StubCampaign(LegoRecipe):
    """Stands in for the stratified campaign, which is Phase B.

    The controller never calls it in this gate (the detector never fires), but
    `build_graph` requires a recipe, and passing a real one keeps the wiring
    identical to the one collection will use.
    """

    def __init__(self) -> None:
        self.calls = 0

    def next(self):
        self.calls += 1
        raise AssertionError(
            "the B-0 gate must not grow; the detector is wired to never fire"
        )


def _build_session(on_round_end):
    if not DEV_TOKENS.exists():
        pytest.skip(f"real token corpus not present at {DEV_TOKENS}")

    torch.manual_seed(0)
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=N_HEADS,
        head_dim=DIM // N_HEADS,
    ).cuda()

    corpus = MemmapCorpus(DEV_TOKENS, vocab_size=VOCAB_SIZE)
    corpus.set_seq_len(SEQ_LEN)
    corpus.set_batch_size(BATCH_SIZE)

    optimizer = AdamWFactory().build(net, lr=1e-4, new_params=None)
    train_loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=Wsd(max_lr=1e-4, warmup=1, total_steps=64),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    config = {
        "model": {
            "dim": 64,
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": SEQ_LEN,
            "n_blocks": 2,
            "n_heads": 2,
            "head_dim": 32,
            "batch_size": BATCH_SIZE,
        },
        "growth": {
            "max_rounds": ROUNDS,
            "train_steps_per_round": STEPS_PER_ROUND,
            "integrate_max_steps": 1,
            "lr": 1e-4,
            "seed": 0,
        },
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": 0,
    }
    return net, corpus, train_loop, build_graph(
        config,
        train_loop=train_loop,
        corpus=corpus,
        val_corpus=corpus,
        optimizer_factory=AdamWFactory(),
        detector=NeverGrowDetector(),
        recipe=StubCampaign(),
        net=net,
        # The engine's OWN per-round hook. The line reads the live context
        # here rather than reaching into the controller: a seam the engine
        # already exposes is the only legitimate way for an experiment to
        # observe it.
        on_round_end=on_round_end,
    )


def _genome() -> dict:
    return {
        "architecture_hash": "b0_gate_stub_architecture",
        "spec_hash": "b0_gate_stub_spec",
        "layers": [{"attention": "softmax", "ffn": "swiglu", "norm": "pre_rms"}],
        "parameter_count": 0,
    }


def _analytic_cost_block() -> dict:
    """Section 5.D at the PROPOSAL horizon, where it is the only cost there is.

    A proposal row has no probe behind it, so there is nothing measured to
    record -- and that is exactly the case the analytic model exists for. The
    gate builds one here so the contract's "analytic on every row" rule is
    exercised where it is hardest to satisfy rather than where it is easiest.
    """
    return as_cost_block(
        analytic=build_cost_model(
            attention_kind=_genome()["layers"][0]["attention"],
            ffn_kind=_genome()["layers"][0]["ffn"],
            dim=DIM,
            n_heads=N_HEADS,
            head_dim=DIM // N_HEADS,
            ffn_hidden_mult=4.0,
            depth=1,
            seq_len=SEQ_LEN,
            trainable_params=1,
        ),
        reason="a proposal row has no probe behind it",
    )


@pytest.fixture(scope="module")
def gate_rows(tmp_path_factory) -> list[dict]:
    """Run the real controller for two rounds, building one row per round."""
    tmp_path = tmp_path_factory.mktemp("b0_gate")

    rounds_seen: list[int] = []
    rows: list[dict] = []
    ledger = Ledger(tmp_path / "candidates.jsonl")
    # A late-bound dispatcher: the callback needs the resolver, which needs the
    # network, which the session builds. The engine still calls exactly one
    # hook, and nothing private is touched -- see `global_step_fn` below for
    # the step count, which is derived from this hook rather than read off the
    # train loop's internals.
    hook: dict[str, object] = {}

    def dispatch(round_index: int) -> None:
        callback = hook.get("on_round_end")
        assert callback is not None, "the round hook fired before it was wired"
        callback(round_index)

    net, corpus, train_loop, session = _build_session(dispatch)

    resolver = ChainContextResolver(
        net=net,
        tour_index=0,
        seeds={
            "candidate_generator": 11,
            "common_random_numbers": 12,
            "corpus_shuffle": 13,
            "torch": 0,
            "fold_assignment": 14,
            "permutation_null": 15,
            "bootstrap": 16,
        },
        event_index_fn=lambda: 0,
        committed_count_fn=lambda: 0,
        round_index_fn=lambda: len(rounds_seen),
        # Derived from the PUBLIC round hook, not from the loop's private
        # `_step_offset`. The library exposes `set_step_offset` and no getter,
        # and the earlier version of this line read the private attribute two
        # lines under a comment claiming nothing private was touched.
        #
        # The derivation is exact rather than approximate: the growth
        # controller requests exactly `train_steps_per_round` steps per round
        # and raises `InsufficientTrainingStepsError` if the segment returns
        # any other count, so a completed round is always exactly that many
        # steps. The launcher will use the same identity for the same reason.
        global_step_fn=lambda: len(rounds_seen) * STEPS_PER_ROUND,
        tokens_consumed_fn=lambda: len(rounds_seen)
        * STEPS_PER_ROUND
        * BATCH_SIZE
        * SEQ_LEN,
        validation_loss_fn=lambda: None,
        corpus_fraction_fn=lambda: None,
        rollback_count_fn=lambda: 0,
    )
    builder = RowBuilder(
        resolver=resolver,
        selection_policy_id="scale1_line_prereg_a",
        preregistration_id="scale1_line_prereg_a",
    )

    pool = [f"cand_{index:03d}" for index in range(10)]
    draw = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=3, seed=7
    )

    def on_round_end(round_index: int) -> None:
        rounds_seen.append(round_index)
        row = builder.build(
            candidate_id=draw.members[0],
            genome=_genome(),
            horizon=Horizon.PROPOSAL,
            draw=draw,
            candidate_pool_size=len(pool),
            cost=_analytic_cost_block(),
        )
        ledger.append(row)
        rows.append(row)

    hook["on_round_end"] = on_round_end
    report = session.growth_controller.run(stop_flag=lambda: False)

    corpus.close()
    assert report is not None
    assert len(rows) == ROUNDS, f"expected {ROUNDS} rounds, got {len(rows)}"
    # The stub campaign must never have been reached.
    assert session.recipe.calls == 0
    return rows


def test_every_row_satisfies_the_line_contract(gate_rows):
    for row in gate_rows:
        ok, why = validate_row(row)
        assert ok, why


def test_every_row_carries_what_the_analysis_tooling_reads(gate_rows):
    """Parity with the offline tooling, against a frozen restatement.

    Not an import: `frozen_expectations` states the requirement as literal
    data with the file and date it was read from, so this line's tests never
    depend on another experiment continuing to exist (protocol H10a).
    """
    for row in gate_rows:
        assert row["dataset_schema_version"] == expectation.DATASET_SCHEMA_VERSION
        for key in expectation.REQUIRED_TOP_LEVEL:
            assert key in row, f"row is missing top-level {key}"
        for block in expectation.REQUIRED_BLOCKS:
            assert isinstance(row.get(block), dict), f"{block} must be a dict"
        for field in expectation.REQUIRED_SELECTION_FIELDS:
            assert field in row["selection_context"], (
                f"selection_context is missing {field}"
            )
        for field in expectation.REQUIRED_ANCHOR_FIELDS:
            assert field in row["anchor_observation"], (
                f"anchor_observation is missing {field}"
            )
        assert row["anchor_observation"]["status"] in expectation.ANCHOR_STATUSES


def test_two_rounds_differ_in_exactly_the_fields_that_may_move(gate_rows):
    """The context-freshness trap, asserted at ROW level on a live run."""
    first, second = gate_rows[0]["base_context"], gate_rows[1]["base_context"]
    moved = {key for key in first if first[key] != second[key]}

    assert moved, (
        "two consecutive rounds produced an identical chain context -- the "
        "resolver is reading a stored snapshot, not the live objects"
    )
    assert moved <= set(ROUND_VARYING_FIELDS), (
        f"fields moved that no round may change without a commit: "
        f"{sorted(moved - set(ROUND_VARYING_FIELDS))}"
    )
    for field in ROUND_INVARIANT_FIELDS:
        assert first[field] == second[field], (
            f"{field} changed between rounds without a commit"
        )


def test_the_training_counters_actually_advanced(gate_rows):
    """A frozen counter would satisfy the delta test if nothing else moved."""
    first, second = gate_rows[0]["base_context"], gate_rows[1]["base_context"]
    assert second["round_index"] > first["round_index"]
    assert second["global_step"] > first["global_step"]
    assert second["tokens_consumed"] > first["tokens_consumed"]


def test_the_rows_round_trip_through_the_ledger(gate_rows, tmp_path):
    """A row survives being written and read back, and validates again."""
    ledger = Ledger(tmp_path / "roundtrip.jsonl")
    for row in gate_rows:
        ledger.append(row)
    read_back = list(ledger.read_all())
    assert len(read_back) == len(gate_rows)
    for row in read_back:
        ok, why = validate_row(row)
        assert ok, why
    assert json.dumps(read_back[0])


def test_a_deterministic_lane_cannot_record_certainty(gate_rows):
    """The contract refuses the one field error section 4.11 exists to stop."""
    row = dict(gate_rows[0])
    row["selection_context"] = dict(row["selection_context"])
    row["selection_context"]["lane"] = Lane.TOP.value
    row["selection_context"]["inclusion_probability"] = 1.0
    ok, why = validate_row(row)
    assert not ok
    assert "must be null" in why
