"""The synthetic corpus: symbols, the triple split, scenes and pairs.

Every constant a behaviour depends on is a field of `GeneratorConfig` and every
field is written into the manifest. Nothing that changes what is emitted is
written as a literal at a call site.

Contract: `preregistration_d.md`, which supersedes C only on the two formulas,
the training objects and the bounded donor search. The design -- the block
rule, the no-held-out-symbols rule, the oracle demotion -- is C's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

# --- vocabulary -------------------------------------------------------------
#
# Laid out so that a token's kind is a range test and a token's index inside
# its kind is a subtraction. The pad symbol is 0 because a zero-filled tensor
# is then padding rather than a valid agent, which is the failure mode worth
# making impossible rather than testing for.

PAD = 0
BOS = 1
SEP = 2
QUERY = 3
ARROW = 4

AGENT_BASE = 5
OBJECT_BASE = 69
RELATION_BASE = 133

AGENTS = 64
OBJECTS = 64
RELATIONS = 6

VOCAB_SIZE = RELATION_BASE + RELATIONS  # 139, the arm this lane collected first

# The vocabulary control needs several arms to share one output layer, so the
# number of role SLOTS reserved in the vocabulary is a config field and the
# number of ACTIVE symbols is another. `GeneratorConfig`'s defaults reproduce
# the collected corpus exactly -- 6 relation slots, 6 active -- and an arm that
# widens the namespace leaves the agent and object bases where they are, so a
# token id means the same thing in every arm.
MAX_ROLE_SLOTS = 64


def agent_token(index: int) -> int:
    return AGENT_BASE + index


def object_token(index: int) -> int:
    return OBJECT_BASE + index


def relation_token(index: int) -> int:
    return RELATION_BASE + index


def agent_index(token: int) -> int:
    return token - AGENT_BASE


def is_agent(token: int) -> bool:
    return AGENT_BASE <= token < AGENT_BASE + AGENTS


# --- the triple split -------------------------------------------------------

BLOCK_MODULUS = 20
TRAIN_BLOCKS = frozenset(range(0, 16))
CALIBRATION_BLOCKS = frozenset({16})
DEV_BLOCKS = frozenset({17})
TEST_BLOCKS = frozenset({18, 19})


def block_of(agent: int, relation: int, obj: int) -> int:
    """`preregistration_c.md` section 3. No seed, no table, no randomness.

    `gcd(13, 20) = 1`, so for a fixed `(agent, relation)` the object index
    sweeps every residue: no symbol is confined to one block.
    """
    return (agent + 7 * relation + 13 * obj) % BLOCK_MODULUS


def blocks_for(split: str, condition: str) -> frozenset[int]:
    """Which blocks the QUERIED triple may come from.

    `seen` is the memorisation control and always reads the train block;
    `novel_combination` reads the evaluation split's own block, which is what
    makes it never-trained.
    """
    if condition == "calibration":
        return CALIBRATION_BLOCKS
    if condition == "seen":
        return TRAIN_BLOCKS
    if condition != "novel_combination":
        raise ValueError(f"unknown condition {condition!r}")
    if split == "dev":
        return DEV_BLOCKS
    if split == "test":
        return TEST_BLOCKS
    raise ValueError(f"{condition!r} is not generated for split {split!r}")


# --- configuration ----------------------------------------------------------
#
# `cells` is the (facts_per_scene, distance) grid. `distance = 0` is the
# positive control: the bound fact is adjacent to the query, so `recency` is
# correct by construction and the cell is excluded from every gate.

@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 20260912
    cells: tuple[tuple[int, int], ...] = (
        (4, 0), (4, 2),
        (6, 0), (6, 2), (6, 5),
        (8, 0), (8, 2), (8, 5),
    )
    relation_distractors: int = 1
    object_distractors: int = 1
    pairs_per_evaluation_cell: int = 1000
    training_scenes: int = 400_000
    calibration_training_scenes: int = 40_000
    calibration_holdout_scenes: int = 4_000
    max_donor_attempts: int = 64
    max_scene_attempts: int = 32
    max_abandoned_share: float = 0.01
    symbol_floor: int = 2_000
    max_seq_len: int = 64
    # --- role vocabulary and role order, the axes of the vocabulary control ---
    # `relations`/`objects` are how many symbols the generator SAMPLES;
    # `relation_slots`/`object_slots` are how many the vocabulary RESERVES.
    # Reserved-but-inactive slots are never sampled, never a target and never
    # an answer, which is what makes them safe where a held-out symbol is not.
    relations: int = RELATIONS
    objects: int = OBJECTS
    relation_slots: int = RELATIONS
    object_slots: int = OBJECTS
    # "aro" writes each fact as `agent relation object` and the query as
    # `? r o =>`; "aor" swaps the two roles in BOTH places, so it moves the
    # global role order and not query adjacency alone.
    fact_order: str = "aro"
    arm: str = "arm_observed"
    # NOT specified by preregistration_d. The training difficulty mix is
    # uniform over `cells`, which is the only mix that does not privilege a
    # cell the evaluation grid treats as equal. Recorded here and in the
    # manifest so it is a stated constant and not an accident of the loop.
    training_cell_mix: str = "uniform_over_cells"

    @property
    def vocab_size(self) -> int:
        return RELATION_BASE + self.relation_slots

    def __post_init__(self) -> None:
        if self.fact_order not in ("aro", "aor"):
            raise ValueError(f"unknown fact order {self.fact_order!r}")
        if self.relations > self.relation_slots or self.objects > self.object_slots:
            raise ValueError("more active symbols than reserved slots")
        if self.relation_slots > MAX_ROLE_SLOTS or self.object_slots > MAX_ROLE_SLOTS:
            raise ValueError("role slots exceed the reserved namespace")
        if self.object_slots != OBJECTS:
            raise ValueError("the object base is fixed at 64 slots; moving it renumbers relations")

    def as_manifest(self) -> dict:
        out = asdict(self)
        out["vocab_size"] = self.vocab_size
        return out


# --- deterministic randomness ----------------------------------------------
#
# Rejection sampling on `getrandbits` rather than `randrange`, so the emitted
# stream depends on this file and not on a CPython implementation detail. The
# determinism test compares two separate processes; it should be testing the
# generator, not the interpreter.

class Draw:
    def __init__(self, seed: int) -> None:
        import random

        self._rng = random.Random(seed)

    def below(self, n: int) -> int:
        if n <= 0:
            raise ValueError("below() needs a positive bound")
        bits = (n - 1).bit_length()
        while True:
            value = self._rng.getrandbits(bits) if bits else 0
            if value < n:
                return value

    def permutation(self, n: int) -> list[int]:
        out = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.below(i + 1)
            out[i], out[j] = out[j], out[i]
        return out


# --- a scene ----------------------------------------------------------------

Fact = tuple[int, int, int]  # (agent, relation, object), all as indices


@dataclass(frozen=True)
class Scene:
    facts: tuple[Fact, ...]
    queried_at: int
    split: str
    condition: str
    facts_per_scene: int
    distance: int
    pair_id: int
    member: int
    fact_order: str = "aro"

    @property
    def queried(self) -> Fact:
        return self.facts[self.queried_at]

    @property
    def answer(self) -> int:
        return self.queried[0]

    def tokens(self) -> tuple[int, ...]:
        """`<bos> (a r o ;)*F ? r o =>  answer`.

        The prefix is `1 + 4F + 4` tokens and the answer is the one after it,
        so `target_position` is the prefix length.
        """
        out = [BOS]
        # `facts` always means (agent, relation, object); only the TOKEN order
        # moves, in the facts and the query together, so every consumer that
        # reads roles rather than positions is unaffected by the arm.
        roles = (
            (lambda r, o: [relation_token(r), object_token(o)])
            if self.fact_order == "aro"
            else (lambda r, o: [object_token(o), relation_token(r)])
        )
        for agent, relation, obj in self.facts:
            out += [agent_token(agent)] + roles(relation, obj) + [SEP]
        _, relation, obj = self.queried
        out += [QUERY] + roles(relation, obj) + [ARROW]
        out.append(agent_token(self.answer))
        return tuple(out)

    @property
    def target_position(self) -> int:
        return 1 + 4 * len(self.facts) + 4


class SceneRejected(Exception):
    """No legal donor, or no legal fact set, within the frozen attempt bounds."""


@dataclass
class Tally:
    """What the generator had to throw away. Reported per cell, never hidden."""

    requested: int = 0
    abandoned: int = 0
    donor_attempts: int = 0
    scene_attempts: int = 0

    def as_manifest(self) -> dict:
        return asdict(self)


# --- scene construction -----------------------------------------------------

def _pick_queried(draw: Draw, blocks: frozenset[int], relations: int, objects: int) -> Fact:
    """Agent and relation uniform, object uniform among those in `blocks`.

    Drawing the agent first is what keeps the ANSWER distribution uniform over
    the 64 agents, which is the symbol floor the leakage test checks.
    """
    agent = draw.below(AGENTS)
    relation = draw.below(relations)
    legal = [j for j in range(objects) if block_of(agent, relation, j) in blocks]
    if not legal:
        raise SceneRejected("no object places this (agent, relation) in the block set")
    return (agent, relation, legal[draw.below(len(legal))])


def _find_donor(
    draw: Draw,
    queried: Fact,
    blocks: frozenset[int],
    limit: int,
    tally: Tally,
    relations: int,
    objects: int,
) -> tuple[int, Fact]:
    """The agent the counterfactual swaps in, and the fact it is swapped from.

    Two conditions, both from `preregistration_c.md` section 4.1, and both
    necessary because the block rule reads the agent index -- so the swap moves
    BOTH affected triples:

        block(donor_agent, r_q, o_q)   stays in the queried triple's block set
        block(queried_agent, r_d, o_d) lands in the train block

    The donor fact shares neither the queried relation nor the queried object,
    so swapping cannot disturb the distractor counts.

    Enumerated in increasing agent index from the queried agent, so the search
    is reproducible from the seed and bounded by `limit`.
    """
    agent_q, relation_q, object_q = queried
    relation_start = draw.below(relations)
    object_start = draw.below(objects)
    for step in range(1, limit + 1):
        tally.donor_attempts += 1
        donor_agent = (agent_q + step) % AGENTS
        if donor_agent == agent_q:
            continue
        if block_of(donor_agent, relation_q, object_q) not in blocks:
            continue
        for dr in range(relations):
            relation_d = (relation_start + dr) % relations
            if relation_d == relation_q:
                continue
            for do in range(objects):
                object_d = (object_start + do) % objects
                if object_d == object_q:
                    continue
                if block_of(donor_agent, relation_d, object_d) not in TRAIN_BLOCKS:
                    continue
                if block_of(agent_q, relation_d, object_d) not in TRAIN_BLOCKS:
                    continue
                return donor_agent, (donor_agent, relation_d, object_d)
    raise SceneRejected("no legal donor within the attempt bound")


def _train_fact(
    draw: Draw,
    agent: int,
    relation_q: int | None,
    object_q: int | None,
    share_relation: bool,
    share_object: bool,
    relations: int,
    objects: int,
) -> Fact:
    """A distractor or filler fact for `agent`, always from the train block.

    `share_relation` builds the one fact that shares the queried relation,
    `share_object` the one that shares the queried object; neither builds a
    second copy of the queried key, because the other field is forced to
    differ.
    """
    relation_start = draw.below(relations)
    object_start = draw.below(objects)
    for dr in range(relations):
        relation = relation_q if share_relation else (relation_start + dr) % relations
        if not share_relation and relation_q is not None and relation == relation_q:
            continue
        for do in range(objects):
            obj = object_q if share_object else (object_start + do) % objects
            if not share_object and object_q is not None and obj == object_q:
                continue
            if share_relation and obj == object_q:
                continue
            if share_object and relation == relation_q:
                continue
            if block_of(agent, relation, obj) in TRAIN_BLOCKS:
                return (agent, relation, obj)
            if share_object:
                break
        if share_relation:
            break
    raise SceneRejected("no train-block fact for this agent under these constraints")


def build_scene(
    draw: Draw,
    config: GeneratorConfig,
    split: str,
    condition: str,
    facts_per_scene: int,
    distance: int,
    pair_id: int,
    tally: Tally,
    paired: bool,
) -> tuple[Scene, Scene | None]:
    """One scene, and its counterfactual partner when `paired`.

    The scene is CONSTRUCTED to admit a legal donor rather than built and then
    checked, which is what makes the rejection rate a property of the block
    arithmetic instead of of luck.
    """
    blocks = blocks_for(split, condition)
    for _ in range(config.max_scene_attempts):
        tally.scene_attempts += 1
        try:
            return attempt_scene(
                draw, config, split, condition, facts_per_scene,
                distance, pair_id, tally, paired, blocks,
            )
        except SceneRejected:
            continue
    raise SceneRejected("no scene within the attempt bound")


def attempt_scene(
    draw: Draw,
    config: GeneratorConfig,
    split: str,
    condition: str,
    facts_per_scene: int,
    distance: int,
    pair_id: int,
    tally: Tally,
    paired: bool,
    blocks: frozenset[int],
) -> tuple[Scene, Scene | None]:
    queried = _pick_queried(draw, blocks, config.relations, config.objects)
    agent_q, relation_q, object_q = queried

    taken = {agent_q}
    if paired:
        donor_agent, donor_fact = _find_donor(
            draw, queried, blocks, config.max_donor_attempts, tally,
            config.relations, config.objects,
        )
        taken.add(donor_agent)
    else:
        donor_agent, donor_fact = None, None

    def fresh_agent() -> int:
        for step in range(AGENTS):
            candidate = (draw.below(AGENTS) + step) % AGENTS
            if candidate not in taken:
                taken.add(candidate)
                return candidate
        raise SceneRejected("no distinct agent left")

    others: list[Fact] = []
    for _ in range(config.relation_distractors):
        others.append(_train_fact(draw, fresh_agent(), relation_q, object_q, True, False,
                                  config.relations, config.objects))
    for _ in range(config.object_distractors):
        others.append(_train_fact(draw, fresh_agent(), relation_q, object_q, False, True,
                                  config.relations, config.objects))
    if donor_fact is not None:
        others.append(donor_fact)
    while len(others) + 1 < facts_per_scene:
        others.append(_train_fact(draw, fresh_agent(), relation_q, object_q, False, False,
                                  config.relations, config.objects))
    if len(others) + 1 != facts_per_scene:
        raise SceneRejected("the distractor structure does not fit this scene size")

    queried_at = facts_per_scene - 1 - distance
    if not 0 <= queried_at < facts_per_scene:
        raise ValueError(f"distance {distance} does not fit {facts_per_scene} facts")
    order = draw.permutation(len(others))
    facts: list[Fact | None] = [None] * facts_per_scene
    facts[queried_at] = queried
    slot = 0
    for which in order:
        while facts[slot] is not None:
            slot += 1
        facts[slot] = others[which]
    built = tuple(f for f in facts if f is not None)

    one = Scene(
        facts=built, queried_at=queried_at, split=split, condition=condition,
        facts_per_scene=facts_per_scene, distance=distance,
        pair_id=pair_id, member=0, fact_order=config.fact_order,
    )
    if not paired or donor_agent is None:
        return one, None

    donor_at = built.index(donor_fact)
    swapped = list(built)
    swapped[queried_at] = (donor_agent, relation_q, object_q)
    swapped[donor_at] = (agent_q, donor_fact[1], donor_fact[2])
    two = Scene(
        facts=tuple(swapped), queried_at=queried_at, split=split, condition=condition,
        facts_per_scene=facts_per_scene, distance=distance,
        pair_id=pair_id, member=1, fact_order=config.fact_order,
    )
    return one, two
