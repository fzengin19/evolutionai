"""Trainable window helper (SPEC v2 — product-line phase A1).

The window generalises the pre-A1 "single newest block" island to a
configurable last-N-blocks trainable region. Frozen prefix gets
``requires_grad=False`` and is excluded from the optimizer's state
AND param-groups (a later unfreeze is unsupported; documented).

Composition root is the SOLE caller of ``apply_trainable_window``;
business logic only reads the resulting ``frozen_count`` /
``frozen_param_ids`` for the split-forward start index.

Activation rule (SPEC T3):
  - Before the first growth commit: window is INACTIVE (no freeze
    applied, full forward, all params in the optimizer). The from-
    scratch product pretraining phase trains every block.
  - After every growth commit: window is ACTIVE; ``frozen_count =
    len(blocks) - N``; the prefix is frozen; ``set_island_start_idx``
    is called with ``frozen_count`` so the next forward+backward
    skips the prefix under ``no_grad``.

The helper is a pure function of ``(net, optim, n)`` -- no side
effects beyond the two mutating calls (``requires_grad_`` on params,
``del optim.state[p]`` and list-mutation on ``param_groups``). The
same call is idempotent: re-applying the window on an already-frozen
prefix is a no-op (the ``requires_grad`` / state / param_groups ops
are themselves idempotent on the target state).
"""

from __future__ import annotations

import torch.nn as nn


def frozen_param_ids(net: nn.Module, n: int) -> set[int]:
    """Return ``id(p)`` for every parameter in the frozen prefix.

    Frozen prefix = ``net.blocks[0 : len(net.blocks) - n]`` (empty when
    ``len(net.blocks) <= n``), PLUS the prefix's cross-connections
    (``net.cross_connections[0 : len(net.blocks) - n]``) -- the frozen
    base is not just the blocks, it is everything upstream of the
    trainable island, cross-connections included. ``n`` is the window
    size; ``n >= 1``.

    The prefix helper only identifies block + cross-connection parameters.
    The caller may also freeze the top-level embedding/tail through
    ``include_top_level=False`` in :func:`apply_trainable_window` for a
    frozen-base experiment.
    """
    n_blocks = len(net.blocks)
    if n < 1:
        raise ValueError(f"trainable window size must be >= 1; got {n}")
    frozen_count = max(0, n_blocks - n)
    ids: set[int] = set()
    for blk in net.blocks[:frozen_count]:
        for p in blk.parameters():
            ids.add(id(p))
    if hasattr(net, "cross_connections") and net.cross_connections:
        for cross in net.cross_connections[:frozen_count]:
            for p in cross.parameters():
                ids.add(id(p))
    return ids


def trainable_param_ids(
    net: nn.Module,
    n: int,
    *,
    include_top_level: bool = True,
) -> set[int]:
    """Return ``id(p)`` for the active trainable island.

    Always-trainable set = the LAST ``n`` blocks + their cross
    connections, plus ``embed`` + ``final_norm`` + ``lm_head`` when
    ``include_top_level=True``. ``n`` is the window size; ``n >= 1``.

    With ``include_top_level=True`` this is the inverse of
    :func:`frozen_param_ids` for the live parameter list. With
    ``include_top_level=False`` the top-level tail is intentionally
    outside the active island and is frozen by :func:`apply_trainable_window`.
    """
    n_blocks = len(net.blocks)
    if n < 1:
        raise ValueError(f"trainable window size must be >= 1; got {n}")
    frozen_count = max(0, n_blocks - n)
    ids: set[int] = set()
    for blk in net.blocks[frozen_count:]:
        if hasattr(blk, "new"):
            new_module = blk.new
            island = getattr(new_module, "trainable_island", None)
            if island is not None:
                for p in island:
                    ids.add(id(p))
        # Wrapper-level extension: a ``MaskedBlock`` subclass may
        # carry its own trainable parameters (e.g. the arm-C
        # ``GatelessResidualMaskedBlock``'s `residual_proj` Linear,
        # which lives on the wrapper, not on ``new``). Yield them
        # via a ``trainable_island`` attribute on the wrapper
        # itself -- the additive seam is opt-in (default MaskedBlock
        # has no such attribute, so every existing caller's
        # behaviour is unchanged).
        wrapper_island = getattr(blk, "trainable_island", None)
        if wrapper_island is not None:
            for p in wrapper_island:
                ids.add(id(p))
        gate = getattr(blk, "mask", None)
        if isinstance(gate, nn.Parameter):
            ids.add(id(gate))
    if hasattr(net, "cross_connections") and net.cross_connections:
        for cross in net.cross_connections[frozen_count:]:
            for p in cross.parameters():
                ids.add(id(p))
    if include_top_level:
        if hasattr(net, "embed") and net.embed is not None:
            for p in net.embed.parameters():
                ids.add(id(p))
        if hasattr(net, "final_norm") and net.final_norm is not None:
            for p in net.final_norm.parameters():
                ids.add(id(p))
        if hasattr(net, "lm_head") and net.lm_head is not None:
            for p in net.lm_head.parameters():
                ids.add(id(p))
    return ids


def apply_trainable_window(
    net: nn.Module,
    optim: object,
    n: int,
    *,
    include_top_level: bool = True,
) -> int:
    """Apply the trainable window to ``net`` + ``optim``.

    Behaviour:
      - ``net.blocks[0 : len(blocks) - n]``: every parameter is set
        ``requires_grad=False``.
      - When ``include_top_level=False``, ``embed``, ``final_norm`` and
        ``lm_head`` are frozen too; this matches the scale-1/5
        new-island-only measurement regime.
      - The remaining (trainable) parameters are explicitly set
        ``requires_grad=True`` (idempotent re-application handles the
        "previously-frozen, now-back-in-the-window" case after a
        second commit shifts the window left by one block).
      - ``optim.param_groups``: frozen params are removed from every
        group's ``params`` list.
      - ``optim.state``: any state entry whose key is a frozen param is
        dropped.
      - Returns ``frozen_count`` (``max(0, len(blocks) - n)``), the
        value the split-forward ``island_start_idx`` should be set to.

    The ``optim`` argument is duck-typed (``torch.optim.Optimizer``
    shape). When ``optim`` is ``None`` or lacks ``param_groups`` /
    ``state`` the param-group / state mutations are skipped; only the
    ``requires_grad_`` calls run.

    Idempotent: re-applying on an already-frozen prefix is a no-op
    (``requires_grad_(False)`` on a ``False`` flag is a no-op;
    removing a param already absent from a group's ``params`` is a
    no-op; deleting a state key already absent is a no-op).
    """
    n_blocks = len(net.blocks)
    if n < 1:
        raise ValueError(f"trainable window size must be >= 1; got {n}")
    frozen_count = max(0, n_blocks - n)
    frozen_ids = frozen_param_ids(net, n)
    trainable_ids = trainable_param_ids(
        net, n, include_top_level=include_top_level
    )
    if not include_top_level:
        # The frozen-base policy is an exact island partition: every
        # parameter not in the new-Lego island is excluded, including
        # top-level modules and any inherited wrapper parameters.
        frozen_ids.update(
            id(p) for p in net.parameters() if id(p) not in trainable_ids
        )

    # Apply requires_grad: frozen -> False, trainable -> True. The
    # ``trainable_ids`` re-set covers the case where the window
    # shrinks (a previously-frozen block comes back into the trainable
    # window when ``len(blocks)`` grows); the controller only ever
    # shifts the window leftward (more blocks added), so a previously
    # frozen block stays frozen, but the symmetric ``True`` re-set
    # keeps the helper correct for any future caller.
    for p in net.parameters():
        if id(p) in frozen_ids:
            p.requires_grad_(False)
            p.grad = None
        elif id(p) in trainable_ids:
            p.requires_grad_(True)
        elif not include_top_level:
            p.requires_grad_(False)
            p.grad = None

    # Optim mutations are best-effort: the helper survives a missing
    # or untyped ``optim`` so it can be reused on a freshly-built
    # net whose optimizer hasn't been wired yet.
    if optim is None:
        return frozen_count
    groups = getattr(optim, "param_groups", None)
    state = getattr(optim, "state", None)
    if groups is not None and isinstance(groups, list):
        for group in groups:
            params = group.get("params")
            if not isinstance(params, list):
                continue
            kept = [p for p in params if id(p) not in frozen_ids]
            if len(kept) != len(params):
                group["params"] = kept
    if state is not None and isinstance(state, dict):
        for p in list(state.keys()):
            if id(p) in frozen_ids:
                del state[p]

    return frozen_count


__all__ = [
    "apply_trainable_window",
    "frozen_param_ids",
    "trainable_param_ids",
]
