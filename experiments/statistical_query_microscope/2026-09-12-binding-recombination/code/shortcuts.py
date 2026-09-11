"""The five shortcut bases of `preregistration_c.md` section 9.1, and nothing else.

They are here because G1 is defined as `model_accuracy - best_shortcut_accuracy`
and a gate cannot be evaluated without the number it subtracts. The imitation
metrics -- total variation, model-wrong agreement, pair-response match -- and
the structural candidates of section 9.3 are a later delivery and are not in
this file.

Every query returns a distribution over U-scene: a weight per agent present in
the scene, summing to one, with no smoothing constant. Accuracy is the expected
top-1 under section 9's rule that ties are uniform over the tied set, which for
a selection query uniform over `S` is `1/|S|` when the answer is in `S`. It is
computed, not sampled, so it carries no tie-breaking noise.
"""

from __future__ import annotations

import collections
import json

QUERY_IDS = ("presence", "marginal", "recency", "position", "suffix_backoff")


class TrainingTables:
    """Continuation counts read off the training stream's `=>` position only.

    ponytail: the only context this experiment ever queries is the one at the
    arrow, so the table is built over 400,000 positions rather than over all
    ~12 million. The answers are identical -- a context ending in `=>` occurs
    nowhere else in the grammar -- and the table is the same size as the
    corpus's line count. If a later delivery ever queries another position,
    this becomes a full n-gram table and nothing else changes.

    The contract's backoff runs over suffix lengths 4, 3, 2, 1 ending at `=>`:
    `(? r o =>)`, `(r o =>)`, `(o =>)`, `(=>)`. The first two select the same
    training rows -- `?` is a constant of the grammar -- so length 4 is length
    3 and the table holds three levels, which is a property of the grammar and
    is recorded rather than a shortcut taken here.
    """

    def __init__(self):
        self.answers: collections.Counter = collections.Counter()
        self.by_relation_object: dict = collections.defaultdict(collections.Counter)
        self.by_object: dict = collections.defaultdict(collections.Counter)
        self.scenes = 0

    def add(self, relation: int, obj: int, answer: int) -> None:
        self.answers[answer] += 1
        self.by_relation_object[(relation, obj)][answer] += 1
        self.by_object[obj][answer] += 1
        self.scenes += 1

    @classmethod
    def from_file(cls, path) -> "TrainingTables":
        tables = cls()
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                agent, relation, obj = record["queried"]
                tables.add(relation, obj, agent)
        return tables

    def backoff_counts(self, relation: int, obj: int):
        """Longest matching context first; `(=>)` always matches, so it ends."""
        exact = self.by_relation_object.get((relation, obj))
        if exact:
            return exact, 3
        loose = self.by_object.get(obj)
        if loose:
            return loose, 2
        return self.answers, 1


def _normalised(weights: dict) -> dict:
    total = float(sum(weights.values()))
    if total <= 0.0:
        raise ValueError("a query returned no mass; the empty case is handled above it")
    return {agent: weight / total for agent, weight in weights.items()}


def _uniform(agents) -> dict:
    return {agent: 1.0 / len(agents) for agent in agents}


def presence(record, agents, tables) -> dict:
    return _uniform(agents)


def marginal(record, agents, tables) -> dict:
    return _normalised({agent: 1.0 + tables.answers.get(agent, 0) for agent in agents})


def recency(record, agents, tables) -> dict:
    return {record["facts"][-1][0]: 1.0}


def position(record, agents, tables) -> dict:
    return {record["facts"][0][0]: 1.0}


def suffix_backoff(record, agents, tables) -> dict:
    _, relation, obj = record["queried"]
    counts, _level = tables.backoff_counts(relation, obj)
    restricted = {agent: float(counts.get(agent, 0)) for agent in agents}
    if sum(restricted.values()) <= 0.0:
        # "add-1 over U-scene if it puts zero mass there" -- which is uniform.
        return _uniform(agents)
    return _normalised(restricted)


QUERIES = {
    "presence": presence,
    "marginal": marginal,
    "recency": recency,
    "position": position,
    "suffix_backoff": suffix_backoff,
}


def expected_top1(distribution: dict, answer: int) -> float:
    """Section 9: ties are uniform over the tied set, never an index order."""
    best = max(distribution.values())
    winners = [agent for agent, weight in distribution.items() if weight == best]
    return (1.0 / len(winners)) if answer in winners else 0.0


def accuracy_over(records, query_id: str, tables) -> float:
    query = QUERIES[query_id]
    total = 0.0
    for record in records:
        agents = [fact[0] for fact in record["facts"]]
        total += expected_top1(query(record, agents, tables), record["queried"][0])
    return total / len(records) if records else float("nan")


def top1_of(distribution: dict):
    """The single agent a query names, or `None` where it names a tied set."""
    best = max(distribution.values())
    winners = [agent for agent, weight in distribution.items() if weight == best]
    return winners[0] if len(winners) == 1 else None
