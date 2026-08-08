"""Function-preserving macro-stage migration with content-dependent dynamic exit.

``StagedRecurrentNetwork`` WRAPS the loaded ``MindNetwork`` (the parent
checkpoint's own module instances and weights -- nothing is reconstructed or
re-initialized) and reorganizes its forward into four macro-stages over the
16 code-indexed blocks:

    stem      = blocks [0, 4)   one pass
    stage A   = blocks [4, 8)   recurrent, hard max 3 total passes
    stage B   = blocks [8, 12)  recurrent, hard max 3 total passes
    synthesis = blocks [12, 16) one pass

Each stage pass replays the ORIGINAL per-block step (`cross -> block`) with
shared stage weights, so Q/K/V, attention, Mamba and FFN are recomputed from
the updated hidden state on every extra pass. The pre-stage prefix of the
``prior`` tuple is captured ONCE per stage entry and reused verbatim by every
pass -- external hyper taps are never re-accumulated -- while within-stage
``prior`` entries are rebuilt from the current pass. Downstream always sees
exactly ONE ``prior`` entry per block; the recorded per-block inputs are
blended with the same per-token weights as the stage output so downstream
hyper taps (block 12 reads block 11's input) stay consistent.

Halting policy (the ONLY new parameters, per stage):

    g_t = clamp(tanh(w . x_t + b), min=0)      w: (1, dim), b: (1,), zero-init

Zero init makes ``g == 0`` exactly => the migrated model performs one pass
per stage and is BIT-IDENTICAL to the parent (the recurrence feature is
architecturally present; the initial POLICY is halt). ``tanh'(0) = 1`` and
clamp's boundary keep the gradient alive at init.

Two execution paths, explicitly separated:

- ``mode == "soft"`` (training surrogate; also the primary eval path):
  differentiable ACT-style dense recurrence -- both extra candidate passes
  are ALWAYS computed and mixed per token with cumulative continue weights
  ``c_2 = g(y_1)``, ``c_3 = c_2 * g(y_2)``. This deliberately pays the
  maximum recurrence cost every training step (reported as the training
  cost, separately from hard inference). The expected extra pass count
  (``mean(c_2) + mean(c_3)`` summed over stages) is exposed through
  ``consume_ponder_cost()`` for the ponder regularizer.
- ``mode == "hard"`` (dynamic inference; eval/no-grad only): per-SAMPLE
  halting -- a sequence continues iff its mean continue score exceeds
  ``HARD_CONTINUE_THRESHOLD``. Halted samples DO NOT execute another stage
  pass (continuing samples are gathered, the stage runs on the subset only,
  results are scattered back). ``hard_counters`` records real per-sample
  block executions so tests can prove genuine compute skipping; a masked
  dense update would not change the counters and is not used.

Known limitation (stated, not hidden): cached token-by-token DECODE is not
implemented; all paths here are full-sequence training/prefill.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.lego import LegoBlock

__all__ = [
    "MIGRATION_ID",
    "STAGE_SPANS",
    "MAX_TOTAL_PASSES",
    "HARD_CONTINUE_THRESHOLD",
    "StageHaltGate",
    "StagedRecurrentNetwork",
    "migrate_to_staged",
    "register_gate_params",
    "stage_extra_macs_per_token",
]

MIGRATION_ID = "macro-stages-2026-07-08-stem4-a4-b4-syn4"
STAGE_SPANS: dict[str, tuple[int, int]] = {
    "stem": (0, 4),
    "stage_a": (4, 8),
    "stage_b": (8, 12),
    "synthesis": (12, 16),
}
RECURRENT_STAGES = ("stage_a", "stage_b")
MAX_TOTAL_PASSES = 3
HARD_CONTINUE_THRESHOLD = 0.5


class StageHaltGate(nn.Module):
    """Per-token continue gate in [0, 1); exactly 0 (HALT) at the zero init.

    ``clamp(tanh(z), min=0)``: tanh keeps the gradient alive at ``z == 0``
    (slope 1) and clamp's boundary passes gradient at exactly 0, so the
    zero-initialized gate is trainable while the initial function is a
    bit-exact single pass. The pre-activation ``z`` is exposed for
    diagnostics (a fully negative ``z`` population means the gate has
    collapsed shut -- reported, per protocol, as "gates stayed shut").
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 1)
        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    def raw_score(self, x: Tensor) -> Tensor:
        return self.proj(x)

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self.proj(x)).clamp(min=0.0)


def _fresh_hard_counters() -> dict:
    return {
        key: {
            # samples that executed pass 1 / 2 / 3 (pass 1 == batch size)
            "pass_samples": [0, 0, 0],
            # per-sample block executions actually run (skipped work absent)
            "sample_block_execs": 0,
            # module-level block invocations (each may cover a sub-batch)
            "block_invocations": 0,
        }
        for key in RECURRENT_STAGES
    }


class StagedRecurrentNetwork(nn.Module):
    """Macro-stage recurrent view over a loaded ``MindNetwork``.

    Holds the parent network as the ``net`` submodule (same parameter and
    optimizer-state objects) plus two ``StageHaltGate``s. ``state_dict``
    round-trips through derived checkpoints; ``architecture_record`` is
    delegated so the checkpoint store keeps recording the parent
    architecture (migration metadata travels in the checkpoint ``extra``).
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        if int(getattr(net, "n_layers", -1)) != 16:
            raise ValueError(
                f"macro-stage mapping is defined for 16 blocks; "
                f"got n_layers={getattr(net, 'n_layers', None)}"
            )
        for idx, blk in enumerate(net.blocks):
            inner = getattr(blk, "new", blk)
            if isinstance(inner, LegoBlock):
                raise RuntimeError(
                    f"block {idx} is a Lego dock; the plain-block stage replay "
                    f"(base_taps=()) would be wrong -- refusing to migrate"
                )
        self.net = net
        self.gate_a = StageHaltGate(int(net.dim))
        self.gate_b = StageHaltGate(int(net.dim))
        self.mode = "soft"
        self._pending_ponder: Tensor | None = None
        self.hard_counters = _fresh_hard_counters()
        self.last_stage_stats: dict = {}
        # Eval-only per-window mean continue weight (batch,) per stage; used
        # by the gate-vs-difficulty correlation report.
        self.last_window_gate: dict = {}
        # Test hook: when a dict is supplied, every recurrent stage records
        # the (id, clone) of each captured-prefix entry per pass so the
        # external-tap non-accumulation invariant is directly checkable.
        self.debug_capture: dict | None = None

    # -- delegation the training/checkpoint stack expects -------------------
    @property
    def lm_head(self) -> nn.Module:
        return self.net.lm_head

    def architecture_record(self):
        return self.net.architecture_record()

    # -- ponder seam ----------------------------------------------------------
    def consume_ponder_cost(self) -> Tensor | None:
        """Return the last forward's expected-extra-pass tensor and clear it."""
        cost = self._pending_ponder
        self._pending_ponder = None
        return cost

    def reset_hard_counters(self) -> None:
        self.hard_counters = _fresh_hard_counters()

    # -- building blocks ------------------------------------------------------
    def _block_call(self, idx: int, x: Tensor, ckpt: bool) -> Tensor:
        blk = self.net.blocks[idx]
        if ckpt and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as _ckpt

            return _ckpt(blk, x, (), use_reentrant=False)
        return blk(x, ())

    def _run_span(
        self, x: Tensor, prior: tuple, s: int, e: int, ckpt: bool
    ) -> tuple[Tensor, tuple]:
        """Original per-block step for a one-pass span (mirrors
        ``MindNetwork.forward``; blocks here are plain, so ``base_taps=()``)."""
        net = self.net
        for i in range(s, e):
            x_in = x
            x = net.cross_connections[i](x, prior)
            x = self._block_call(i, x, ckpt)
            prior = prior + (x_in,)
        return x, prior

    def _stage_pass(
        self, x: Tensor, prefix: tuple, s: int, e: int, ckpt: bool
    ) -> tuple[Tensor, list[Tensor]]:
        """ONE complete pass of a recurrent stage.

        ``prefix`` is the captured pre-stage ``prior`` tuple, reused verbatim
        (external taps are never re-accumulated); within-stage entries are
        rebuilt from the CURRENT pass so within-stage hyper taps read the
        updated hidden state.
        """
        net = self.net
        local_prior = prefix
        xins: list[Tensor] = []
        for i in range(s, e):
            x_in = x
            x = net.cross_connections[i](x, local_prior)
            x = self._block_call(i, x, ckpt)
            local_prior = local_prior + (x_in,)
            xins.append(x_in)
        return x, xins

    # -- soft (training surrogate) ---------------------------------------------
    def _run_stage_soft(
        self, x: Tensor, prior: tuple, key: str, gate: StageHaltGate, ckpt: bool
    ) -> tuple[Tensor, tuple, Tensor]:
        s, e = STAGE_SPANS[key]
        prefix = prior  # captured ONCE; every pass reuses this exact tuple
        if self.debug_capture is not None:
            self.debug_capture.setdefault(key, []).append(
                [(id(t), t.detach().clone()) for t in prefix]
            )
        y, xins = self._stage_pass(x, prefix, s, e, ckpt)
        ponder = x.new_zeros((), dtype=torch.float32)
        c: Tensor | None = None
        gate_means = []
        for _ in range(MAX_TOTAL_PASSES - 1):
            g = gate(y)  # (batch, seq, 1); each token reads only itself
            c = g if c is None else c * g
            if self.debug_capture is not None:
                self.debug_capture[key].append(
                    [(id(t), t.detach().clone()) for t in prefix]
                )
            y_raw, xins_raw = self._stage_pass(y, prefix, s, e, ckpt)
            # c == 0 exactly at init => y + 0*(y_raw - y) == y: the mixed
            # output (and every recorded input below) is the one-pass value.
            y = y + c * (y_raw - y)
            xins = [xi + c * (xr - xi) for xi, xr in zip(xins, xins_raw)]
            ponder = ponder + c.float().mean()
            gate_means.append(g)
        if not torch.is_grad_enabled():
            # Eval-only diagnostics (kept out of the compiled training graph).
            g2, g3 = gate_means
            self.last_stage_stats[key] = {
                "path": "soft",
                "gate2_mean": float(g2.float().mean()),
                "gate2_std": float(g2.float().std()),
                "gate3_mean": float(g3.float().mean()),
                "raw_score_mean": float(gate.raw_score(y).float().mean()),
                "expected_extra_passes": float(ponder),
            }
            self.last_window_gate[key] = g2.float().mean(dim=(1, 2)).cpu()
        return y, prefix + tuple(xins), ponder

    # -- hard (dynamic inference) -----------------------------------------------
    def _run_stage_hard(
        self, x: Tensor, prior: tuple, key: str, gate: StageHaltGate
    ) -> tuple[Tensor, tuple]:
        s, e = STAGE_SPANS[key]
        n_blocks = e - s
        prefix = prior
        batch = int(x.shape[0])
        counters = self.hard_counters[key]

        y, xins = self._stage_pass(x, prefix, s, e, False)
        counters["pass_samples"][0] += batch
        counters["sample_block_execs"] += n_blocks * batch
        counters["block_invocations"] += n_blocks

        pass_counts = torch.ones(batch, dtype=torch.long, device=x.device)
        alive = torch.arange(batch, device=x.device)
        c: Tensor | None = None
        for extra_idx in range(1, MAX_TOTAL_PASSES):
            g = gate(y.index_select(0, alive))  # aligned with ``alive``
            score = g.float().mean(dim=(1, 2))  # per-sample continue score
            cont = score > HARD_CONTINUE_THRESHOLD
            alive = alive[cont]
            c = g[cont] if c is None else c[cont] * g[cont]
            if alive.numel() == 0:
                break
            prefix_sub = tuple(p.index_select(0, alive) for p in prefix)
            y_sub = y.index_select(0, alive)
            y_raw, xins_raw = self._stage_pass(y_sub, prefix_sub, s, e, False)
            y = y.index_copy(0, alive, y_sub + c * (y_raw - y_sub))
            new_xins = []
            for xi, xr in zip(xins, xins_raw):
                xi_sub = xi.index_select(0, alive)
                new_xins.append(
                    xi.index_copy(0, alive, xi_sub + c * (xr - xi_sub))
                )
            xins = new_xins
            n_alive = int(alive.numel())
            counters["pass_samples"][extra_idx] += n_alive
            counters["sample_block_execs"] += n_blocks * n_alive
            counters["block_invocations"] += n_blocks
            pass_counts[alive] += 1

        frac = [
            float((pass_counts == k).float().mean()) for k in (1, 2, 3)
        ]
        self.last_stage_stats[key] = {
            "path": "hard",
            "halt_after_pass_frac": frac,
            "hard_mean_passes": float(pass_counts.float().mean()),
        }
        return y, prefix + tuple(xins)

    # -- forward -------------------------------------------------------------
    def forward(
        self,
        tokens: Tensor,
        targets: Tensor | None = None,
        return_hidden: bool = False,
        checkpoint_blocks: bool = False,
    ) -> Tensor:
        del targets
        net = self.net
        x = net.embed(tokens)
        prior: tuple = ()
        x, prior = self._run_span(x, prior, 0, 4, checkpoint_blocks)
        if self.mode == "hard":
            if self.training or torch.is_grad_enabled():
                raise RuntimeError(
                    "hard mode is inference-only (eval + no_grad); the "
                    "training surrogate is the soft path"
                )
            x, prior = self._run_stage_hard(x, prior, "stage_a", self.gate_a)
            x, prior = self._run_stage_hard(x, prior, "stage_b", self.gate_b)
            self._pending_ponder = None
        else:
            x, prior, ponder_a = self._run_stage_soft(
                x, prior, "stage_a", self.gate_a, checkpoint_blocks
            )
            x, prior, ponder_b = self._run_stage_soft(
                x, prior, "stage_b", self.gate_b, checkpoint_blocks
            )
            self._pending_ponder = ponder_a + ponder_b
        x, prior = self._run_span(x, prior, 12, 16, checkpoint_blocks)
        if self.debug_capture is not None:
            self.debug_capture["outer_prior_len"] = len(prior)
        x = net.final_transition(x)
        x = net.final_norm(x)
        if return_hidden:
            return x
        return net.lm_head(x)


def migrate_to_staged(net: nn.Module) -> tuple[StagedRecurrentNetwork, dict]:
    """Wrap the LOADED parent network into the macro-stage view.

    Reuses the parent's module instances/weights (shared objects; the
    restored optimizer state stays attached). Returns the wrapper and a
    migration report; the new gate parameters are listed in a fixed,
    deterministic order (stage A weight/bias, then stage B weight/bias).
    """
    device = next(net.parameters()).device
    staged = StagedRecurrentNetwork(net).to(device)
    # ``.to()`` must not disturb the zero init (paranoia, mirrors the BP
    # experiment's reset-after-move discipline).
    staged.gate_a.reset_zero_init()
    staged.gate_b.reset_zero_init()
    new_params = [
        staged.gate_a.proj.weight,
        staged.gate_a.proj.bias,
        staged.gate_b.proj.weight,
        staged.gate_b.proj.bias,
    ]
    report = {
        "migration_id": MIGRATION_ID,
        "stage_spans": {k: list(v) for k, v in STAGE_SPANS.items()},
        "max_total_passes": MAX_TOTAL_PASSES,
        "hard_continue_threshold": HARD_CONTINUE_THRESHOLD,
        "new_params": new_params,
        "added_param_count": int(sum(p.numel() for p in new_params)),
    }
    return staged, report


def _gate_group_template(base_group: dict, params: list, *, weight_decay: float,
                         warmup: int) -> dict:
    g = {k: v for k, v in base_group.items() if k != "params"}
    g["params"] = params
    g["weight_decay"] = float(weight_decay)
    g["warmup"] = int(warmup)
    return g


def register_gate_params(optimizer, new_params: list, *, warmup: int) -> dict:
    """Deterministically add the gate parameters to the restored sf_normuon.

    Mirrors the base convention (and the BP experiment): 2-D weights keep
    the base 2-D group's weight_decay, 1-D biases get weight_decay=0; both
    fresh groups ramp their eta over ``warmup`` steps while every
    pre-existing group keeps its restored state untouched.
    """
    two_d = [p for p in new_params if p.ndim >= 2]
    one_d = [p for p in new_params if p.ndim < 2]
    base_g = optimizer.param_groups[0]
    added = []
    if two_d:
        optimizer.add_param_group(_gate_group_template(
            base_g, two_d, weight_decay=float(base_g["weight_decay"]),
            warmup=warmup))
        added.append({"ndim": 2, "n_params": len(two_d),
                      "weight_decay": float(base_g["weight_decay"]),
                      "warmup": int(warmup)})
    if one_d:
        optimizer.add_param_group(_gate_group_template(
            base_g, one_d, weight_decay=0.0, warmup=warmup))
        added.append({"ndim": 1, "n_params": len(one_d), "weight_decay": 0.0,
                      "warmup": int(warmup)})
    return {"added_groups": added, "total_groups": len(optimizer.param_groups)}


def stage_extra_macs_per_token(*, dim: int, ffn_mult: int, n_stage_blocks: int,
                               extra_passes: int) -> int:
    """Rough dense-matmul MAC budget of extra stage passes, per token.

    Per plain block: attention qkv+out projections (~4*dim^2 for the
    softmax/sparse blocks; mamba2 differs but is the same order) plus the
    SwiGLU FFN (3 * dim * ffn_mult*dim). Used for reporting the
    block-equivalent overhead, not for any calibration decision.
    """
    per_block = 4 * dim * dim + 3 * dim * (ffn_mult * dim)
    return int(extra_passes * n_stage_blocks * per_block)
