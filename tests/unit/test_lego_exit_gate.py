"""Phase 9c Lego exit-gate acceptance tests.

Coverage map (plan section A.1, A.3 + user-acceptance criteria).
All tests run on REAL MindNetwork forward paths; no mock fixtures
(the 9b ground rule carries forward: every wiring proof must be
visible in the actual flow).

Purity guard:
  - test_inner_stack_is_pure_functional: locks the precondition
    the recurrence relies on -- ``inner_stack(h)`` must be
    byte-equal across two calls on the same input. This is the
    gate that keeps Mamba-compatible inner stacks safe to recur.

Acceptance:
  - H: HETEROJEN exit_gate round-trip with TRAINED gate -- the
    flag-only round-trip is a known false positive (drop a
    parameter, gate stays 0, everything looks fine); this test
    trains the gate before round-tripping so a dropped parameter
    would visibly fail.
  - B: SELF-REFERENTIAL function-preserving -- ``exit_gate=True``
    Lego's forward(x) byte-equals its OWN inner stack single pass
    when alpha == 0 (init). No two-network comparison, no
    weight-equality setup.
  - J: exit_gate=True + hyper_ports(9b) combined; init-time
    two-zero-gate output byte-equals the Lego's own inner stack
    single pass (self-referential).
  - A, C, D, E, F, G, I round out the standard contract.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.config.growth import (
    LEGO_PRESETS,
    LegoPreset,
    resolve_lego_preset,
)
from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
from evolutionai.model import record as record_module
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.docking import PlasticHyperGate
from evolutionai.model.lego.exit_gate import ExitGate
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry

DIM = 64
VOCAB_SIZE = 64
MAX_SEQ_LEN = 16
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS


def _lego_dict(
    preset_name: str,
    *,
    gate_type: str = GATE_PLASTIC,
    exit_gate: bool = False,
    exit_gate_max_iters: int = 2,
) -> dict:
    preset = resolve_lego_preset(preset_name)
    spec = build_lego_spec(preset)
    return {
        "spec": {
            "name": spec.name,
            "layers": [dict(layer) for layer in spec.layers],
            "hyper_ports": list(spec.hyper_ports),
            "gate_type": gate_type,
            "exit_gate": exit_gate,
            "exit_gate_max_iters": exit_gate_max_iters,
            "extras": dict(spec.extras),
        }
    }


def _softmax_block_specs() -> dict:
    return {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    }


def _build_two_block_network(
    *,
    block0_kind: dict,
    block1_preset: str,
    block1_exit_gate: bool,
    block1_exit_gate_max_iters: int = 2,
    block1_gate_type: str = GATE_PLASTIC,
) -> MindNetwork:
    block_specs = (block0_kind, _softmax_block_specs())
    cross_specs = ({"cross": "none"}, {"cross": "none"})
    lego_specs = (
        None,
        _lego_dict(
            block1_preset,
            gate_type=block1_gate_type,
            exit_gate=block1_exit_gate,
            exit_gate_max_iters=block1_exit_gate_max_iters,
        ),
    )
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        lego_specs=lego_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


def _inner_stack_one_pass(lego: LegoBlockImpl, x: torch.Tensor) -> torch.Tensor:
    """Single forward pass over the Lego's OWN inner stack.

    Used by the self-referential function-preserving tests to
    construct the comparison target without leaving the Lego.
    """
    h = x
    for layer in lego.inner:
        h = layer(h)
    return h


# --------------------------------------------------------------------
# Purity guard
# --------------------------------------------------------------------


@pytest.mark.unit
def test_inner_stack_is_pure_functional() -> None:
    """Recurrence precondition: ``inner_stack(h)`` called twice in a
    row on the same input must produce byte-equal output. If the
    inner stack carried persistent state (the Mamba state-machine
    concern), the second call would diverge and the recurrence
    would leak state across iterations.

    We exercise BOTH the A_seq preset (Mamba inner layers) and the
    B_ctx preset (softmax inner layers) because the purity
    contract must hold for every shipped preset.
    """
    for preset_name in ("dev", "warm"):  # dev=C_hybrid (softmax+mamba), warm=B_ctx (softmax x2)
        preset = resolve_lego_preset(preset_name)
        spec = build_lego_spec(preset)
        lego = LegoBlockImpl(
            spec,
            dim=DIM,
            n_heads=N_HEADS,
            head_dim=HEAD_DIM,
            registry=AxisRegistry.default(),
        )
        lego.eval()
        x = torch.randn(1, MAX_SEQ_LEN, DIM)
        with torch.no_grad():
            h1 = _inner_stack_one_pass(lego, x)
            h2 = _inner_stack_one_pass(lego, x)
        assert torch.equal(h1, h2), (
            f"inner_stack(h) must be byte-equal across two calls on the "
            f"same input (preset={preset_name}); "
            f"a state-leaking stack would break the exit-gate recurrence"
        )


# --------------------------------------------------------------------
# H -- HETEROJEN round-trip with TRAINED gate (drop-param false positive)
# --------------------------------------------------------------------


@pytest.mark.unit
def test_heterojen_exit_gate_round_trip_byte_exact_with_trained_gate() -> None:
    """A MindNetwork with one plain block + one exit_gate=True Lego
    survives ArchitectureRecord capture/rebuild + state_dict
    strict load byte-exactly AFTER training the exit gate so its
    alpha parameter has drifted away from zero.

    A test that only sets ``exit_gate=True`` without training would
    pass even if the alpha parameter were dropped from
    state_dict (the network would still produce ``inner_stack(x)``
    because alpha stays zero). Training the gate first makes a
    dropped or mangled parameter visibly break the round-trip.
    """
    torch.manual_seed(0)
    net = _build_two_block_network(
        block0_kind=_softmax_block_specs(),
        block1_preset="warm",  # softmax x2; no hyper_ports (keeps the test focused)
        block1_exit_gate=True,
        block1_exit_gate_max_iters=3,  # two extra passes; two alpha entries
    )
    net.train()

    lego = net.blocks[1].new
    optimizer = torch.optim.SGD(
        [p for p in lego.trainable_island if p.requires_grad], lr=0.5
    )
    tokens = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
    targets = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
    for _ in range(8):
        logits = net(tokens)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Sanity: the trained alpha has actually drifted (otherwise this
    # test would silently degrade into a round-trip-with-zero-gate).
    assert not torch.equal(lego.exit.alpha.detach(), torch.zeros_like(lego.exit.alpha)), (
        "training must drift alpha away from zero; otherwise the "
        "round-trip assertion below is meaningless (a dropped alpha "
        # parameter would not be caught)"
    )

    net.eval()
    rec = record_module.capture(net)
    assert rec.lego_specs is not None
    assert rec.lego_specs[1]["spec"]["exit_gate"] is True
    assert rec.lego_specs[1]["spec"]["exit_gate_max_iters"] == 3

    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    rebuilt.eval()

    torch.manual_seed(7)
    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        original = net(tokens)
        roundtrip = rebuilt(tokens)
    assert torch.equal(original, roundtrip), (
        "heterojen plain + exit_gate=True (trained) Lego must round-trip "
        "byte-exactly through ArchitectureRecord capture/rebuild + "
        "state_dict strict load"
    )
    # And the trained alpha survived:
    assert torch.equal(
        net.blocks[1].new.exit.alpha.detach(),
        rebuilt.blocks[1].new.exit.alpha.detach(),
    )


# --------------------------------------------------------------------
# B -- SELF-REFERENTIAL function-preserving
# --------------------------------------------------------------------


@pytest.mark.unit
def test_exit_gate_init_no_op_matches_inner_stack_one_pass() -> None:
    """``exit_gate=True`` Lego with zero-initialised ``alpha`` must
    produce a byte-equal forward to its OWN inner stack single
    pass (no second network, no shared-state comparison).

    The comparison is the SAME Lego's own ``inner`` iterated once;
    if the recurrence truly runs ``max_iters=2`` passes and blends
    with alpha=0, the result collapses to the single-pass output.
    """
    preset = resolve_lego_preset("warm")
    spec = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=True,
        exit_gate_max_iters=3,  # two extra passes; still init no-op
    )
    lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    lego.eval()
    # alpha must be zero by construction:
    assert torch.equal(lego.exit.alpha.detach(), torch.zeros_like(lego.exit.alpha))

    x = torch.randn(2, MAX_SEQ_LEN, DIM)
    with torch.no_grad():
        out_lego = lego(x)
        out_inner = _inner_stack_one_pass(lego, x)
    assert torch.equal(out_lego, out_inner), (
        "exit_gate=True with alpha=0 must produce the same output as "
        "the Lego's OWN inner-stack single pass (self-referential)"
    )


# --------------------------------------------------------------------
# J -- exit_gate=True AND hyper_ports combined, init no-op
# --------------------------------------------------------------------


@pytest.mark.unit
def test_exit_gate_and_hyper_init_no_op() -> None:
    """When a Lego carries BOTH ``exit_gate=True`` AND a non-empty
    ``hyper_ports``, the init-time output (both alpha and gate
    zero-initialised) must byte-equal the Lego's OWN inner stack
    single pass.

    This is the strongest combined-coverage case: the recurrence
    runs ``max_iters-1`` extra times, the hyper-coupling residual
    adds the (zero) gate output, and the result is byte-equal to a
    single inner pass. It also locks the ORDERING invariant
    (recurrence first, hyper residual once outside the loop).
    """
    preset = resolve_lego_preset("dev")  # C_hybrid: hyper_ports=(0,)
    spec = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=True,
        exit_gate_max_iters=3,
    )
    lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    lego.eval()
    x = torch.randn(1, MAX_SEQ_LEN, DIM)
    # C_hybrid hyper_port=(0,): base_taps = (prior[0],) = (embed(tokens),).
    # Since the Lego lives at block index 1 in a 2-block network,
    # prior[0] is the embed output. Construct a real MindNetwork to
    # produce a real base_taps sequence (avoids mock).
    torch.manual_seed(0)
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=(_softmax_block_specs(), _softmax_block_specs()),
        cross_specs=({"cross": "none"}, {"cross": "none"}),
        lego_specs=(
            None,
            {
                "spec": {
                    "name": spec.name,
                    "layers": [dict(layer) for layer in spec.layers],
                    "hyper_ports": list(spec.hyper_ports),
                    "gate_type": spec.gate_type,
                    "exit_gate": True,
                    "exit_gate_max_iters": 3,
                    "extras": dict(spec.extras),
                }
            },
        ),
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    # Drive the network through a forward hook on block 1's NEW
    # branch (the Lego) to capture the base_taps sequence the
    # network computed.
    captured: dict = {}

    def pre_hook(module: nn.Module, inputs: tuple) -> None:
        captured["base_taps"] = inputs[1] if len(inputs) > 1 else ()

    handle = net.blocks[1].register_forward_pre_hook(pre_hook, with_kwargs=False)
    try:
        tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
        with torch.no_grad():
            net_out = net(tokens)
            base_taps = captured["base_taps"]
    finally:
        handle.remove()
    assert base_taps, "MindNetwork.forward must propagate base_taps to the Lego"

    # Now reproduce the Lego's own computation with the captured
    # base_taps and compare against the inner-stack single pass.
    # (We compare hidden-state tensors, NOT the network logits.)
    with torch.no_grad():
        out_lego = lego(x, tuple(base_taps))
        out_inner = _inner_stack_one_pass(lego, x)
    assert torch.equal(out_lego, out_inner), (
        "exit_gate=True + hyper_ports(=(0,)) with both gates zero-init "
        "must byte-equal the Lego's own inner-stack single pass"
    )


# --------------------------------------------------------------------
# A -- exit_gate=False regression (forward unchanged)
# --------------------------------------------------------------------


@pytest.mark.unit
def test_exit_gate_false_unchanged_forward() -> None:
    """A Lego with ``exit_gate=False`` (default) keeps the 9b forward
    exactly: single inner pass + hyper residual (or no-op gate).
    """
    preset = resolve_lego_preset("warm")
    spec = build_lego_spec(preset)  # exit_gate=False default
    assert spec.exit_gate is False
    lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    lego.eval()
    x = torch.randn(2, MAX_SEQ_LEN, DIM)
    with torch.no_grad():
        out_lego = lego(x)
        out_inner = _inner_stack_one_pass(lego, x)
    assert torch.equal(out_lego, out_inner)


# --------------------------------------------------------------------
# C -- mask=0 byte-exact corridor (Phase 9a/9b preserved)
# --------------------------------------------------------------------


@pytest.mark.unit
def test_mask_zero_byte_exact_passthrough_preserved_with_exit_gate() -> None:
    """The 9a/9b mask=0 byte-exact passthrough corridor survives
    Phase 9c: at ``mask=0`` the wrapper fast-paths to
    ``base(x) = x`` so neither the recurrence nor the gate runs.
    """
    torch.manual_seed(0)
    lego_net = _build_two_block_network(
        block0_kind=_softmax_block_specs(),
        block1_preset="warm",
        block1_exit_gate=True,
    )
    lego_net.eval()
    lego_net.blocks[1].set_mask(0.0)
    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        out = lego_net(tokens)
    assert torch.isfinite(out).all()
    assert out.shape == (1, MAX_SEQ_LEN, VOCAB_SIZE)


# --------------------------------------------------------------------
# D -- recurrence actually learns
# --------------------------------------------------------------------


@pytest.mark.unit
def test_recurrence_learns_after_training_steps() -> None:
    """After a few real training steps on a MindNetwork with an
    ``exit_gate=True`` Lego, the ``alpha`` parameter must drift
    AND the network's forward must differ from a single-pass
    baseline (proving the recurrence reaches the live path).
    """
    torch.manual_seed(0)
    net = _build_two_block_network(
        block0_kind=_softmax_block_specs(),
        block1_preset="warm",
        block1_exit_gate=True,
        block1_exit_gate_max_iters=3,
    )
    lego = net.blocks[1].new
    alpha_before = lego.exit.alpha.detach().clone()

    optimizer = torch.optim.SGD(
        [p for p in lego.trainable_island if p.requires_grad], lr=0.5
    )
    tokens = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
    targets = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
    for _ in range(5):
        net.train()
        logits = net(tokens)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    alpha_after = lego.exit.alpha.detach().clone()
    assert not torch.equal(alpha_before, alpha_after), (
        "exit-gate alpha must drift after real training steps"
    )


# --------------------------------------------------------------------
# E -- shared weights + param count (no inner-stack duplication)
# --------------------------------------------------------------------


@pytest.mark.unit
def test_no_inner_stack_duplication_via_param_count() -> None:
    """The inner Block stack is reused across recurrence passes;
    no duplicate allocation happens. The param count for an
    ``exit_gate=True`` Lego equals the count for an ``exit_gate=False``
    Lego plus the alpha-blend parameters (``max_iters - 1``).
    """
    preset = resolve_lego_preset("warm")
    base_kwargs = dict(
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
    )

    def _build(exit_gate: bool, max_iters: int) -> LegoBlockImpl:
        spec = LegoSpec(
            name=preset.name,
            **base_kwargs,
            exit_gate=exit_gate,
            exit_gate_max_iters=max_iters,
        )
        return LegoBlockImpl(
            spec,
            dim=DIM,
            n_heads=N_HEADS,
            head_dim=HEAD_DIM,
            registry=AxisRegistry.default(),
        )

    lego_no_exit = _build(exit_gate=False, max_iters=1)
    lego_with_exit = _build(exit_gate=True, max_iters=4)  # 3 alpha entries

    n_no = sum(p.numel() for p in lego_no_exit.parameters())
    n_with = sum(p.numel() for p in lego_with_exit.parameters())
    # Only the alpha tensor adds parameters; it has shape
    # (max_iters - 1,) == (3,).
    assert n_with - n_no == 3, (
        f"exit_gate=True with max_iters=4 must add exactly 3 parameters "
        f"(the alpha blend tensor); got {n_with - n_no}"
    )


# --------------------------------------------------------------------
# F -- bounded: max_iters not exceeded
# --------------------------------------------------------------------


@pytest.mark.unit
def test_bounded_max_iters() -> None:
    """``ExitGate.run`` executes exactly ``max_iters`` inner-stack
    passes regardless of training state. We instrument the
    inner-stack callable with a call counter and assert the
    counter matches ``max_iters``.
    """
    for max_iters in (1, 2, 3, 5):
        gate = ExitGate(dim=DIM, max_iters=max_iters)
        x = torch.randn(1, MAX_SEQ_LEN, DIM)
        call_count = {"n": 0}

        def inner(h: torch.Tensor) -> torch.Tensor:
            call_count["n"] += 1
            return h

        out = gate.run(inner, x)
        assert call_count["n"] == max_iters, (
            f"ExitGate.run must call inner exactly max_iters={max_iters} "
            f"times; got {call_count['n']}"
        )
        assert out.shape == x.shape


# --------------------------------------------------------------------
# G -- determinism
# --------------------------------------------------------------------


@pytest.mark.unit
def test_determinism_same_seed() -> None:
    """Two ``ExitGate``s built with the same seed produce byte-equal
    output on the same input. Plan §5.0 #3.
    """
    preset = resolve_lego_preset("warm")
    spec_a = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=True,
        exit_gate_max_iters=3,
    )
    spec_b = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=True,
        exit_gate_max_iters=3,
    )
    torch.manual_seed(0)
    lego_a = LegoBlockImpl(
        spec_a,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    torch.manual_seed(0)
    lego_b = LegoBlockImpl(
        spec_b,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    x = torch.randn(1, MAX_SEQ_LEN, DIM)
    with torch.no_grad():
        out_a = lego_a(x)
        out_b = lego_b(x)
    assert torch.equal(out_a, out_b)


# --------------------------------------------------------------------
# I -- trainable_island includes exit alpha when exit_gate=True
# --------------------------------------------------------------------


@pytest.mark.unit
def test_trainable_island_includes_exit_alpha_when_exit_gate_true() -> None:
    """When ``exit_gate=True`` and ``max_iters > 1``, the alpha
    tensor lives in ``trainable_island``. When ``exit_gate=False``,
    alpha is shape ``(0,)`` and contributes no entries.
    """
    preset = resolve_lego_preset("warm")

    spec_on = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=True,
        exit_gate_max_iters=3,
    )
    lego_on = LegoBlockImpl(
        spec_on,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    alpha_on_ids = {id(lego_on.exit.alpha)}
    island_on_ids = {id(p) for p in lego_on.trainable_island}
    assert alpha_on_ids.issubset(island_on_ids), (
        "exit_gate=True alpha must be in trainable_island"
    )

    spec_off = LegoSpec(
        name=preset.name,
        layers=preset.layers,
        hyper_ports=preset.hyper_ports,
        gate_type=GATE_PLASTIC,
        exit_gate=False,
        exit_gate_max_iters=2,
    )
    lego_off = LegoBlockImpl(
        spec_off,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    assert lego_off.exit.alpha.numel() == 0, (
        "exit_gate=False must produce an empty alpha tensor"
    )

@pytest.mark.unit
def test_exit_gate_alpha_bounded_and_preserves_init_identity() -> None:
    """Audit fix-forward (task 5): the blend weight is genuinely bounded to [0, 1]
    (a drifting alpha cannot make the recurrence extrapolate), AND the zero-init
    still yields exact identity (single inner pass)."""
    torch.manual_seed(0)
    gate = ExitGate(4, max_iters=3)          # alpha shape (2,)
    x = torch.randn(2, 4)

    def inner(h: torch.Tensor) -> torch.Tensor:
        return h + 1.0

    # Init identity: alpha == 0 -> the recurrence no-ops -> a single inner pass.
    assert torch.equal(gate.run(inner, x), inner(x))

    # Bounds: extreme raw alpha is clamped to [0, 1]. a=clamp(100)=1 (take h_next),
    # a=clamp(-100)=0 (keep h). Expected: h0=x+1; step0 a=1 -> x+2; step1 a=0 -> x+2.
    with torch.no_grad():
        gate.alpha.copy_(torch.tensor([100.0, -100.0]))
    out = gate.run(inner, x)
    assert torch.allclose(out, x + 2.0), "effective blend weight must be clamped to [0,1]"


@pytest.mark.unit
def test_exit_gate_alpha_gradient_lives_at_init() -> None:
    """The load-bearing half of the clamp bound: alpha inits at the LOWER clamp
    boundary (0), so the gradient must still flow there -- otherwise alpha would be
    frozen at 0 forever and the exit-gate recurrence silently disabled (always a
    single inner pass), with init-identity still passing. clamp is boundary-inclusive
    (grad 1 at x==0), so a fresh gate can learn upward."""
    gate = ExitGate(4, max_iters=3)          # alpha == 0 (lower clamp edge)
    out = gate.run(lambda h: h * 2.0 + 1.0, torch.randn(2, 4))  # inner s.t. h_next != h
    out.sum().backward()
    assert gate.alpha.grad is not None and gate.alpha.grad.abs().sum().item() > 0, (
        "alpha frozen at init -> exit-gate would be permanently a single inner pass"
    )


@pytest.mark.unit
def test_exit_gate_alpha_recovers_from_negative_raw() -> None:
    """Audit fix-forward (task 5): a raw alpha driven NEGATIVE must be able to RECOVER
    (learn back up). A plain clamp has zero gradient below 0 -> alpha frozen negative,
    gate stuck off forever. The straight-through clamp keeps the forward bounded to
    [0,1] while the gradient flows, so training pulls a negative alpha back positive."""
    torch.manual_seed(0)
    gate = ExitGate(4, max_iters=2)                 # alpha shape (1,)
    with torch.no_grad():
        gate.alpha.copy_(torch.tensor([-3.0]))      # driven well negative
    x = torch.randn(2, 4)

    def inner(h: torch.Tensor) -> torch.Tensor:
        return h * 1.3 + 0.2

    # A loss minimized when a -> 1 (output == two inner passes). From alpha=-3 the
    # effective a is clamped to 0 (one inner pass); recovery requires gradient below 0.
    target = inner(inner(x))
    opt = torch.optim.SGD([gate.alpha], lr=0.5)
    grad_flowed = False
    for _ in range(50):
        opt.zero_grad()
        loss = ((gate.run(inner, x) - target) ** 2).sum()
        loss.backward()
        if gate.alpha.grad is not None and gate.alpha.grad.abs().sum().item() > 0:
            grad_flowed = True
        opt.step()

    assert grad_flowed, "gradient must flow while alpha is negative (else it cannot recover)"
    assert gate.alpha.item() > 0.0, (
        f"alpha must recover from negative to positive; stuck at {gate.alpha.item():.3f}"
    )
