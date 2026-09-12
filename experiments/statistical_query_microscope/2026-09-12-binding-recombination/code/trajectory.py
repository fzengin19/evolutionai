"""The behavioural probe of `preregistration_trajectory.md`, and nothing else.

This module builds the three frozen probe sets, scores a net on them, and
folds the result into the metrics section 5 names. It owns no schedule policy
beyond the frozen constants below, it never touches the training RNG, and it
computes no metric of its own: `measure.model_metrics` produces arrow
accuracy, `pair_flip` and top-3, and the obj/rel classification is the one
`diagnose.diagnose` already uses, via `candidates.distractors`.

Why a probe rather than a second pass: the endpoint readings in this lane
cannot distinguish an early plateau from late learning from learn-then-decay,
because the only thing recorded during training was the training loss and the
curves on disk flatten by step 300-600 while endpoint accuracy spans 0.15 to
0.98. See section 1 of the pre-registration.
"""

from __future__ import annotations

import collections
import json

import numpy as np
import torch

from . import candidates, measure
from . import stream as stream_mod
from .padding import padded_example

PREREGISTRATION_ID = "binding_recombination_trajectory"

# Section 4: the five gated F/d shapes, so the far end of a trajectory is
# directly comparable with the G1 and diagnosis numbers already recorded.
PROBE_SHAPES = ((4, 2), (6, 2), (6, 5), (8, 2), (8, 5))
PAIRS_PER_SHAPE = 100
# Section 11: the training split carries no pairs -- every record is `member 0`
# with a `pair_id` of its own -- so it is selected by record and its `pair_flip`
# is `n/a`. The evaluation splits are selected by pair, as section 4 says.
PROBE_SETS = (
    ("train_exact", "training.jsonl", "seen", False),
    ("dev_seen", "dev.jsonl", "seen", True),
    ("dev_novel", "dev.jsonl", "novel_combination", True),
)
RECORDS_PER_SHAPE = 2 * PAIRS_PER_SHAPE

# Section 6. Step 0 is before any parameter update, which is what makes "was
# the asymmetry there at initialisation" answerable. The dense head exists
# because the loss curves on disk fall from about 5.3 to about 2.5 inside the
# first hundred steps, which a flat 50-step grid steps over.
SCHEDULE = (0, 1, 2, 4, 8, 16, 32, 64) + tuple(range(100, 2001, 50))
EXTENSION_SCHEDULE = tuple(range(2250, 5001, 250))
BASE_STEPS = 2_000
EXTENDED_STEPS = 5_000
CHECKPOINT_STEPS = (100, 400, 1000, 2000)
EXTENDED_CHECKPOINT_STEPS = CHECKPOINT_STEPS + (5000,)

# Section 6: frozen before the run so that naming the interesting point
# afterwards is not available.
EXTENSION_THRESHOLD = 0.02
EXTENSION_FROM, EXTENSION_TO = 1500, 2000
# The rule is "more than 0.02". `0.52 - 0.50` is 0.020000000000000018 in f64,
# so a strict `>` would fire on a move that IS the threshold, and whether a run
# is extended would depend on which two floats happened to subtract. The slack
# is float noise and nothing else.
_THRESHOLD_SLACK = 1e-9
# Section 5: below this a ratio is `n/a`, never 0 and never omitted.
WRONG_FLOOR = 50
# Section 7: reported, never gating. bf16 and TF32 are not run-to-run
# deterministic on this hardware, so a prefix is checked with a tolerance.
PREFIX_TOLERANCE = 0.05

SCORING_BATCH = measure.SCORING_BATCH


def _shape_of(record) -> tuple[int, int]:
    return int(record["facts_per_scene"]), int(record["distance"])


def select(path, condition: str, shapes=PROBE_SHAPES, pairs_per_shape: int = PAIRS_PER_SHAPE,
           *, paired: bool = True):
    """Sections 4 and 11: the first N in file order, no RNG, matched by shape.

    Reads the file lazily and stops as soon as every shape is full, because
    `training.jsonl` is 400,000 scenes and the probe needs a few thousand of
    them.

    `paired=True` (the evaluation splits) takes whole pairs: a pair is complete
    when both `member` records of one `pair_id` are present, and half a pair is
    dropped because `pair_flip` is undefined on it. `paired=False` (the training
    split, which has no pairs at all) takes the first `2 * pairs_per_shape`
    records per shape, so the composition matches record for record.
    """
    if not paired:
        return _select_records(path, condition, shapes, 2 * pairs_per_shape)
    want = {tuple(shape) for shape in shapes}
    holding: dict = collections.defaultdict(dict)
    done: dict = {shape: [] for shape in want}
    with open(path) as handle:
        for index, line in enumerate(handle):
            record = json.loads(line)
            if record["condition"] != condition:
                continue
            shape = _shape_of(record)
            if shape not in want or len(done[shape]) >= pairs_per_shape:
                continue
            slot = holding[(shape, record["pair_id"])]
            slot[int(record["member"])] = (index, record)
            if len(slot) == 2:
                done[shape].append(tuple(slot[member] for member in sorted(slot)))
                del holding[(shape, record["pair_id"])]
                if all(len(rows) >= pairs_per_shape for rows in done.values()):
                    break
    short = {f"F{f}/d{d}": len(rows) for (f, d), rows in done.items()
             if len(rows) < pairs_per_shape}
    if short:
        raise ValueError(f"{path}: {condition}: not enough complete pairs: {short}")
    picked = []
    for shape in sorted(want):
        for pair in done[shape]:
            picked.extend(pair)
    return picked


def _select_records(path, condition: str, shapes, records_per_shape: int):
    """Section 11: by record, for a split that has no pairs."""
    want = {tuple(shape) for shape in shapes}
    done: dict = {shape: [] for shape in want}
    with open(path) as handle:
        for index, line in enumerate(handle):
            record = json.loads(line)
            if record["condition"] != condition:
                continue
            shape = _shape_of(record)
            if shape not in want or len(done[shape]) >= records_per_shape:
                continue
            done[shape].append((index, record))
            if all(len(rows) >= records_per_shape for rows in done.values()):
                break
    short = {f"F{f}/d{d}": len(rows) for (f, d), rows in done.items()
             if len(rows) < records_per_shape}
    if short:
        raise ValueError(f"{path}: {condition}: not enough records: {short}")
    return [row for shape in sorted(want) for row in done[shape]]


class ProbeSet:
    """A frozen slice of one corpus file, padded once, with its line indices."""

    def __init__(self, name: str, path, condition: str, width: int, *,
                 paired: bool = True, picked=None):
        rows = select(path, condition, paired=paired) if picked is None else picked
        self.name = name
        self.path = str(path)
        self.condition = condition
        self.paired = bool(paired)
        self.line_indices = [index for index, _ in rows]
        self.records = [record for _, record in rows]
        xs, ys = zip(*(padded_example(r["tokens"], width) for r in self.records))
        self.x = np.asarray(xs, dtype=np.int16)
        self.y = np.asarray(ys, dtype=np.int16)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def ordered_batches(self, size: int):
        for start in range(0, len(self), size):
            yield self.x[start:start + size], self.y[start:start + size]

    def manifest(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "condition": self.condition,
            "paired": self.paired,
            "pair_flip": "measured" if self.paired else "n/a (the split has no pairs)",
            "shapes": [f"F{f}/d{d}" for f, d in PROBE_SHAPES],
            "per_shape": PAIRS_PER_SHAPE if self.paired else RECORDS_PER_SHAPE,
            "per_shape_unit": "pairs" if self.paired else "records",
            "records": len(self),
            "line_indices": self.line_indices,
        }


def build_sets(corpus_dir, width: int) -> list[ProbeSet]:
    return [ProbeSet(name, corpus_dir / filename, condition, width, paired=paired)
            for name, filename, condition, paired in PROBE_SETS]


def objrel(probs, records) -> dict:
    """Where a wrong top-1 lands, per F/d shape. Counts, never bare rates.

    The classification is `diagnose.diagnose`'s, reused rather than restated:
    the scene view, its argmax in agent space, and `candidates.distractors`.
    """
    per_shape: dict = collections.defaultdict(
        lambda: {"n": 0, "n_model_wrong": 0, "on_relation": 0, "on_object": 0, "on_neither": 0})
    for at, record in enumerate(records):
        agents = [fact[0] for fact in record["facts"]]
        view = measure._scene_view(probs[at], stream_mod.scene_agent_tokens(record))
        model_top1 = agents[int(np.argmax(view))]
        truth = record["queried"][0]
        bucket = per_shape[_shape_of(record)]
        bucket["n"] += 1
        if model_top1 == truth:
            continue
        bucket["n_model_wrong"] += 1
        by_relation, by_object = candidates.distractors(record)
        if model_top1 == by_relation:
            bucket["on_relation"] += 1
        elif model_top1 == by_object:
            bucket["on_object"] += 1
        else:
            bucket["on_neither"] += 1
    return {f"F{f}/d{d}": _with_ratio(bucket) for (f, d), bucket in per_shape.items()}


def _with_ratio(bucket: dict) -> dict:
    """`obj_over_rel`, or `None` below the floor. `None` serialises as JSON null
    and is rendered `n/a`; a 0 here would be a measurement that was never made."""
    out = dict(bucket)
    enough = bucket["n_model_wrong"] >= WRONG_FLOOR
    out["obj_over_rel"] = (
        bucket["on_object"] / bucket["on_relation"]
        if enough and bucket["on_relation"] > 0 else None)
    out["floor"] = WRONG_FLOOR
    return out


def pooled_objrel(per_shape: dict) -> dict:
    total = {key: sum(row[key] for row in per_shape.values())
             for key in ("n", "n_model_wrong", "on_relation", "on_object", "on_neither")}
    return _with_ratio(total)


def probe_loss(net, probe_set, device: str) -> float:
    """Token-weighted cross-entropy over the probe set: DEV loss, not training.

    One division over summed totals, for the reason `preregistration_d.md`
    section 2 gives: a mean of per-batch means is the defect the padding
    invariant exists to name.
    """
    from evolutionai.training.losses import CrossEntropyLoss
    loss_fn = CrossEntropyLoss(reduction="sum", ignore_index=stream_mod.IGNORE)
    total, tokens = 0.0, 0
    with torch.no_grad():
        for x_np, y_np in probe_set.ordered_batches(SCORING_BATCH):
            x = torch.as_tensor(np.asarray(x_np), device=device, dtype=torch.long)
            y = torch.as_tensor(np.asarray(y_np), device=device, dtype=torch.long)
            out = loss_fn(net(x).reshape(-1, net.lm_head.weight.shape[0]), y.reshape(-1))
            total += float(out.scalar)
            tokens += int(out.token_count)
    return total / tokens


def probe(net, sets, device: str, step: int) -> dict:
    """One probe point. fp32, no grad, eval, and the training state restored.

    `train_grid` sets TF32 globally and trains under bf16 autocast; `measure.py`
    scores in fp32 in its own process. The flag is restored to False here so
    these numbers are computed the way the endpoint numbers were, and put back
    before returning so the trajectory is not perturbed by its own instrument.
    """
    was_training = bool(net.training)
    was_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    net.eval()
    try:
        point = {"step": int(step), "sets": {}}
        for probe_set in sets:
            probs = measure.freeze(net, probe_set, device)
            per_shape = measure.model_metrics(probs, probe_set.records)
            wrong = objrel(probs, probe_set.records)
            point["sets"][probe_set.name] = {
                "probe_loss": probe_loss(net, probe_set, device),
                "pooled": _pool(per_shape, wrong),
                "by_shape": {
                    name: {
                        "n": row["n"],
                        "u_scene_accuracy": row["u_scene_accuracy"],
                        "pair_flip": row["pair_flip"] if probe_set.paired else None,
                        "pairs": row["pairs"],
                        "u_full_top3": row["u_full_top3"],
                        "objrel": wrong[name.split("/", 1)[1]],
                    }
                    for name, row in sorted(per_shape.items())
                },
            }
        return point
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was_tf32
        if was_training:
            net.train()


def _pool(per_shape: dict, wrong: dict) -> dict:
    """Weighted fold over the rows above, never a second traversal of the data.

    `pair_flip` is `None` -- `n/a` -- when the split carries no pairs, per
    section 11. A 0 there would read as "the answers never differed".
    """
    rows = list(per_shape.values())
    n = sum(row["n"] for row in rows)
    pairs = sum(row["pairs"] for row in rows)
    return {
        "n": n,
        "pairs": pairs,
        "u_scene_accuracy": sum(r["u_scene_accuracy"] * r["n"] for r in rows) / n,
        "pair_flip": (sum(r["pair_flip"] * r["pairs"] for r in rows) / pairs
                      if pairs else None),
        "u_full_top3": sum(r["u_full_top3"] * r["n"] for r in rows) / n,
        "objrel": pooled_objrel(wrong),
    }


def needs_extension(points: list) -> dict:
    """Section 6's rule, at the run level and not the cell level.

    Movement of more than `EXTENSION_THRESHOLD` in pooled arrow accuracy OR
    pooled `pair_flip` between steps 1500 and 2000, on ANY of the three sets.
    Nothing else enters this decision.
    """
    at = {point["step"]: point for point in points}
    if EXTENSION_FROM not in at or EXTENSION_TO not in at:
        return {"extend": False, "reason": "the two comparison steps were not both probed",
                "moves": {}}
    moves, extend = {}, False
    for name in at[EXTENSION_TO]["sets"]:
        early = at[EXTENSION_FROM]["sets"][name]["pooled"]
        late = at[EXTENSION_TO]["sets"][name]["pooled"]
        # Section 11: a metric the split cannot carry is skipped, and an
        # absent metric never counts as movement.
        row = {metric: abs(late[metric] - early[metric])
               for metric in ("u_scene_accuracy", "pair_flip")
               if early.get(metric) is not None and late.get(metric) is not None}
        row["fires"] = any(
            value > EXTENSION_THRESHOLD + _THRESHOLD_SLACK for value in row.values())
        row["metrics_read"] = sorted(key for key in row if key != "fires")
        extend = extend or row["fires"]
        moves[name] = row
    return {"extend": extend, "threshold": EXTENSION_THRESHOLD,
            "between": [EXTENSION_FROM, EXTENSION_TO], "moves": moves}


def prefix_check(curve_every_100: list, reference_every_100: list) -> dict:
    """Section 7: the prefix against the 20,000-step run already on disk.

    Both arguments are the every-100 curve, so the comparison is positional and
    there is no re-derivation to disagree with. Reported with a tolerance and
    never gating: outside it is a finding -- most likely the probe perturbing
    the run -- not a failure.
    """
    points = min(len(reference_every_100), len(curve_every_100))
    deltas = [abs(curve_every_100[at] - reference_every_100[at]) for at in range(points)]
    worst = max(deltas) if deltas else None
    return {
        "points": points,
        "tolerance": PREFIX_TOLERANCE,
        "max_abs_delta": worst,
        "within_tolerance": None if worst is None else bool(worst <= PREFIX_TOLERANCE),
        "gating": False,
    }
