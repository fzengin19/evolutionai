"""LR-fusion harness -- generic per-step trajectory recorder.

The recorder is the load-bearing verdict surface for
later stages (a future schedule-free /
parameter-free / per-region-scale optimizer's
auto-LR trajectory is captured without harness
changes). To stay GENERIC the recorder introspects
``optimizer.param_groups[i]`` dict -- it captures
every numeric attr the optimizer exposes (not a
hardcoded schema).

Why this matters: the user's directive is that the
harness must NOT have to change when a new
auto-LR / schedule-free optimizer lands. A
hardcoded recorder schema (``record["lr"]``,
``record["weight_decay"]``) breaks that contract as
soon as the new optimizer exposes a new scalar
(``record["auto_lr"]``, ``record["d"]``, ...). A
generic introspective recorder handles new scalars
without code change.

Design:
  - ``_NUMERIC_TYPES = (int, float)`` -- only int / float
    attrs are recorded (excludes Tensor, list, etc.).
  - The recorder walks ``param_groups[i]`` and copies
    each numeric attr into a fresh dict (no shared
    state with the live optimizer).
  - The frozen schema is preserved: ``"lr"`` and
    ``"weight_decay"`` are the only attrs we GUARANTEE
    appear for every optimizer (they are PyTorch
    ``Optimizer`` defaults). Any other attr is best-
    effort (it appears if the optimizer exposes it).

The recorder does NOT mutate the optimizer. It does
NOT compute derived quantities (e.g. ``d_coefficient``
from the schedule-free formula) -- a future schedule-free
optimizer that exposes ``d`` directly will be captured
by this recorder verbatim.
"""

from __future__ import annotations

from typing import Any

from evolutionai.core.interfaces.optimizer import OptimizerFactory
from experiments.lr_fusion.verdict import TrajectoryPoint


# Frozen-schema keys (guaranteed on every PyTorch
# ``Optimizer`` instance via the ``defaults`` dict).
# Any other numeric attr the optimizer exposes is recorded
# best-effort -- it appears in the per-group dict if
# present.
_FROZEN_SCHEMA_KEYS: tuple[str, ...] = ("lr", "weight_decay")

# Numeric types we record verbatim.
_NUMERIC_TYPES: tuple[type, ...] = (int, float)


def _introspect_optimizer_groups(optimizer: Any) -> tuple[dict[str, float], ...]:
    """Walk ``optimizer.param_groups`` and return a tuple
    of per-group dicts of numeric attrs.

    The output preserves the param_groups ordering so
    the campaign operator can correlate group index
    with the optimizer's internal group topology.
    Tensor / list / dict attrs are excluded (we only
    log scalars).
    """
    captured: list[dict[str, float]] = []
    for group in optimizer.param_groups:
        per_group: dict[str, float] = {}
        for attr_name, attr_val in group.items():
            if attr_name == "params":
                continue
            if isinstance(attr_val, _NUMERIC_TYPES):
                per_group[str(attr_name)] = float(attr_val)
        captured.append(per_group)
    return tuple(captured)


class TrajectoryRecorder:
    """Per-step (loss + per-group attrs) recorder hook.

    Usage:
        recorder = TrajectoryRecorder()
        for step in range(K):
            ...
            loss = forward_backward_step(net, optimizer, batch)
            recorder.record(step_idx=step, loss=loss,
                             optimizer=optimizer)
        trajectory = recorder.to_trajectory()

    The recorder is GENERIC: it introspects whatever the
    optimizer exposes. The campaign operator can write
    a new optimizer (schedule-free, parameter-free,
    per-region-scale) and the recorder captures its
    scalar attrs without a code change.
    """

    def __init__(self) -> None:
        self._points: list[TrajectoryPoint] = []

    def record(
        self,
        *,
        step_idx: int,
        loss: float,
        optimizer: Any,
    ) -> None:
        """Capture one step. ``optimizer`` is the live
        instance the harness just stepped on (its
        ``param_groups`` are introspected by value --
        no shared state with the live optimizer).
        """
        per_group = _introspect_optimizer_groups(optimizer)
        self._points.append(
            TrajectoryPoint(
                step_idx=int(step_idx),
                loss=float(loss),
                per_group=per_group,
            ),
        )

    def to_trajectory(self) -> tuple[TrajectoryPoint, ...]:
        """Freeze the recorded points as a tuple (the
        verdict dataclass expects an immutable
        ``tuple[TrajectoryPoint, ...]``).
        """
        return tuple(self._points)


def build_factory_optimizer(
    factory: OptimizerFactory,
    *,
    net: Any,
    lr: float,
    new_params: set[int] | None = None,
) -> Any:
    """Thin shim around ``factory.build`` that returns the
    live optimizer instance the harness steps on.

    The recorder captures this exact instance via
    ``record(optimizer=...)`` -- the recorder's
    introspection walks the instance's ``param_groups``
    fresh on every record call, so the trajectory
    reflects the optimizer's evolving state across
    the run.
    """
    return factory.build(net, lr=float(lr), new_params=new_params)