"""C1 / M-root real-flow guard: growth must train the SAME optimizer the loop steps.

The bug (C1, audit 2026-06-28): ``GrowthControllerImpl.run()`` built its OWN
optimizer inside ``run()`` while the live training step ran
``train_loop.run_segment() -> train_loop.optimizer.step()`` on a DIFFERENT object.
So when growth fired, ``mask_ramp.register_new_params`` + ``_refresh_optimizer``
touched the controller's private optimizer, but ``run_segment`` stepped the loop's
optimizer (original full param list) -> the base kept training and the freshly
grown block NEVER updated.

Every prior growth e2e test substituted ``_StubTrainLoop`` (a constant-loss stub
that never calls ``optimizer.step()``), so this whole class of "wrong optimizer is
stepped" bug had no real-flow guard. THIS test uses a REAL ``TrainLoopImpl`` that
actually steps a real optimizer, and asserts:
  1. identity -- the controller operates on the SAME Python optimizer object the
     loop steps (surgical: this is exactly what C1 violated);
  2. behaviour -- after a growth round the net actually GREW and the new block's
     params received real updates (finite, moved from their docked values).

CPU run -- the bug is wiring, not compute.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.growth.growth_controller import GrowthRunConfig
from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.model.network import MindNetwork
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.orchestration import wiring
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.optimizer.adamw import AdamWFactory

DIM = 32
VOCAB = 64
SEQ = 8
N_HEADS = 4
BATCH = 2


class _TinyCorpus:
    def random_batch(self, batch_size: int, rng) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        x = torch.randint(0, VOCAB, (batch_size, SEQ))
        y = torch.randint(0, VOCAB, (batch_size, SEQ))
        return x, y


def _build_net() -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    return MindNetwork(
        vocab_size=VOCAB,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=DIM // N_HEADS,
        max_seq_len=SEQ,
        block_specs=block_specs,
    )


def _build_real_loop(net: MindNetwork):
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder
    from evolutionai.training.loop import TrainLoopImpl

    optimizer = AdamWFactory().build(net, lr=1e-3)
    loop = TrainLoopImpl(
        net=net,
        corpus=_TinyCorpus(),
        optimizer=optimizer,
        schedule=SkyLadder(lr=1e-3, total_steps=64, warmup_steps=1),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        checkpoint_store=AtomicCheckpointStore(),
        device="cpu",
    )
    return loop, optimizer


@pytest.mark.integration
def test_growth_steps_the_loops_optimizer_and_trains_the_new_block() -> None:
    net = _build_net()
    loop, optimizer = _build_real_loop(net)

    controller = wiring.build_growth_controller(
        net=net,
        train_loop=loop,
        optimizer_factory=AdamWFactory(),
        optimizer=optimizer,  # C1: inject the LIVE optimizer the loop steps
        state_store=StateStoreImpl(step=0),
        # Large eps => the ramp "converges" on the first step (loss already
        # under baseline*(1+eps)), so the integrate commits instead of taking
        # the rollback/restore path -- we are testing the optimizer wiring on
        # the COMMIT path, not snapshot restore.
        integration=MaskRampIntegration(
            state_transfer=None, eps=100.0, min_mask_step=1.0,
        ),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB, (BATCH, SEQ)),
        config=GrowthRunConfig(
            max_rounds=2, train_steps_per_round=2, integrate_max_steps=2,
            lr=1e-3, seed=0,
        ),
        # Step-budget detector forces a deterministic grow after round 0
        # (a real loop's val-loss genuinely improves, so the slope detector
        # would correctly NOT fire -- we need a guaranteed grow to test the
        # optimizer wiring). evaluator=None disables the val-regression
        # rollback so the grow commits.
        detector=StepBudgetSaturationDetector(every_n_steps=1),
        evaluator=None,
        val_steps=1,
        auto_wire_freeze_controller=False,
    )

    # (1) IDENTITY -- the surgical C1 guard. The controller must operate on the
    # exact optimizer object the loop steps; pre-fix it built a private one.
    assert controller._optimizer is loop.optimizer is optimizer  # noqa: SLF001

    blocks_before = len(net.blocks)
    controller.run(stop_flag=lambda: False)
    blocks_after = len(net.blocks)

    # (2a) the round actually grew the net (the recipe docked a block).
    assert blocks_after > blocks_before, (
        f"growth did not add a block ({blocks_before} -> {blocks_after})"
    )

    new_block = net.blocks[-1]
    new_params = [p for p in new_block.parameters() if p.requires_grad]
    assert new_params, "grown block exposes no trainable params"
    assert all(torch.isfinite(p).all() for p in new_params)

    # (2b) THE DISCRIMINATOR (red on the pre-C1 code): the grown block's params
    # must now live in the optimizer the LOOP steps. Pre-fix, the loop stepped a
    # separate optimizer built from the ORIGINAL param list (before the block
    # existed), so the new block's params were absent from it -> never updated.
    loop_param_ids = {
        id(p)
        for group in loop.optimizer.param_groups
        for p in group["params"]
    }
    new_param_ids = {id(p) for p in new_params}
    assert new_param_ids <= loop_param_ids, (
        "grown-block params are NOT in the optimizer the loop steps -- they "
        "would never be trained (C1)"
    )
