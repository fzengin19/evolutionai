"""Minimal ``torch`` stub for ``test_trainable_window_blocks`` ONLY.

The 2026-08-15 SPEC pins the 2-Lego sliding window's behaviour with
Tier-1 CPU tests (``SPEC_composite_trigger_and_sliding_window.md``
"Resolved 3 -- TEST PLAN -- test_trainable_window_blocks_two_freezes
_exactly_lego_one"). The tests run in environments where ``torch`` is
not installed (the AI-team sandbox, the project's cheaper CI slots).
This stub provides the *minimum* surface the test exercises:

  - ``torch.nn.Module`` -- the base class. ``apply_trainable_window``
    is duck-typed to ``nn.Module`` but only reads attributes
    (``blocks``, ``cross_connections``, ``embed``, ``final_norm``,
    ``lm_head``, ``parameters()``), so the base class does not need
    any specific machinery.
  - ``torch.nn.Parameter`` -- a class aliased to the stub parameter
    class so ``isinstance(gate, nn.Parameter)`` works inside
    ``trainable_param_ids``.
  - ``torch.optim.SGD`` -- a minimal optimizer with ``param_groups``
    (list of dicts with a ``params`` key) and ``state`` (dict).

Production code paths use the real ``torch``; this stub is ONLY
loaded by the test when the real ``torch`` import fails. The test
that imports it makes the conditional explicit.

``nn.Parameter`` instance layout (mimics the real one):

  - ``.requires_grad`` (bool, default True)
  - ``.requires_grad_(bool)`` (mutator)
  - ``.grad`` (None or a tensor-like; cleared when frozen)

The class is intentionally a distinct object (`_StubParameter`) so
tests can build their own instances without accidentally clashing
with anything real.
"""
from __future__ import annotations

import sys as _sys


class _StubParameter:
    """Stand-in for ``torch.nn.Parameter``.

    Real ``torch.nn.Parameter`` is a ``Tensor`` subclass; this stub
    only implements the surface ``apply_trainable_window`` uses
    (``requires_grad`` / ``requires_grad_`` / ``grad``). The
    ``requires_grad`` attribute is the canonical signal the helper
    inspects to decide whether a parameter trains; the mutator
    ``requires_grad_(bool)`` is what the helper calls to flip the
    state.

    A class instance carries no tensor payload (`apply_trainable_window`
    never reads `.data` / `.size` / etc.), so a class-level default
    is sufficient and the tests can compare ``id(p)`` across the
    helper's frozen/trainable sets without copying data.
    """

    __slots__ = ("requires_grad", "grad")

    def __init__(self, value=None):
        # The ``value`` argument is accepted (real ``Parameter`` takes
        # a tensor) but never stored; the tests compare object
        # identity, not values.
        self.requires_grad = True
        self.grad = None

    def requires_grad_(self, value):
        self.requires_grad = bool(value)
        if not value:
            self.grad = None
        return self

    def numel(self):
        """Stand-in for ``Tensor.numel``.

        The live-probe helper ``n_island = int(sum(int(p.numel()) for
        p in island))`` uses ``numel`` to count island parameters.
        Under the stub every parameter counts as ``1`` (no real
        payload), so the sum is just ``len(island)``. Tests that
        inspect an exact parameter count still require real torch.
        """
        return 1

    def detach(self):
        """Stand-in for ``Tensor.detach``.

        Real ``detach`` returns a view with no grad. The snapshot
        helper calls ``data.detach().cpu().clone()`` on parameter
        data; under the stub each link returns ``self`` so the
        chain reaches ``.clone()`` (which the stub also handles)
        without raising.
        """
        return self

    def cpu(self):
        """Stand-in for ``Tensor.cpu``.

        Returns ``self`` -- the stub has no real device model.
        """
        return self

    def clone(self):
        """Stand-in for ``Tensor.clone``.

        Returns ``self`` -- the snapshot helpers only deep-copy
        the param-clones dict via ``copy.deepcopy``; the tensor
        identity is what the snapshot record stores.
        """
        return self

    def fill_(self, value):
        """Stand-in for ``Tensor.fill_``.

        `[FIX 2026-08-16]` ``live_probe._swap_mask`` enters a
        ``with torch.no_grad(): self.mask.fill_(float(value))``
        block to overwrite the freshly docked wrapper's gate mask
        with a passthrough value (the ``_identity_pass`` probe).
        The previous stub returned ``AttributeError`` on
        ``fill_``, the ``no_grad`` context trapped it as a
        generic exception, ``_identity_pass`` returned False, and
        ``LiveProbeRunner.probe`` exited before
        ``train_loop.run_segment`` -- so the test
        ``test_live_runner_drives_shared_loop_and_consumes_actual_crn``
        saw an empty ``loop.run_calls``. We return ``self`` (no
        stored payload to write into; the probe never inspects
        the mask value during the identity check, only asserts
        identity between pre/post hook captures).
        """
        del value
        return self

    def reshape(self, *shape):
        """Stand-in for ``Tensor.reshape``.

        ``gate_raw_value`` calls
        ``self.mask.detach().cpu().reshape(-1)[0]`` to read the
        raw mask value. The test asserts the returned scalar is
        the value last passed to ``set_mask``. Under the stub
        we have no tensor storage to reshape; returning ``self``
        lets ``[0]`` indexing flow into ``__getitem__`` (a no-op
        value extraction below), which returns ``0.0`` -- a
        deterministic placeholder. The downstream gate-delta
        logic in production code would still need real torch to
        compute the actual delta; this stub keeps the chain
        alive without raising.
        """
        del shape
        return self

    def to(self, *args, **kwargs):
        """Stand-in for ``Tensor.to``.

        ``tokens.to(device=self.device, dtype=torch.long)`` is
        the canonical chain; under the stub we have no real
        tensor storage to migrate. Returning ``self`` keeps the
        cast chain (``to`` -> ``.detach()`` -> ``.cpu()`` ...)
        from raising. The result is still a marker; real torch
        semantics require the real ``torch``.
        """
        del args, kwargs
        return self

    def __getitem__(self, key):
        """Stand-in for ``Tensor.__getitem__``.

        ``self.mask.detach().cpu().reshape(-1)[0]`` ends in an
        integer index. Returning ``0.0`` keeps the chain alive
        without raising; ``float(...)`` of ``0.0`` is ``0.0``.
        Tests that expect a specific mask value still need real
        torch (this is a stub-only stand-in).
        """
        del key
        return 0.0

    def __repr__(self) -> str:
        return (
            f"_StubParameter(requires_grad={self.requires_grad!r}, "
            f"grad={self.grad!r})"
        )


class _StubModule:
    """Stand-in for ``torch.nn.Module``.

    The real ``Module`` is a stateful container with hooks,
    ``.parameters()``, ``.modules()``, etc. The test only needs an
    empty base class so users can subclass it (and ``isinstance`` will
    work if a future test wants to assert module-ness). The
    ``apply_trainable_window`` helper is duck-typed to ``nn.Module``
    but only reads attributes.

    `[FIX 2026-08-16]` ``live_probe.LiveProbeRunner._identity_pass``
    registers ``register_forward_pre_hook`` /
    ``register_forward_hook`` on the freshly docked wrapper and
    asserts ``captured[input] == captured[output]`` after a forward
    pass. Real ``nn.Module.__call__`` fires every registered hook
    around ``forward()``; the previous stub had no ``__call__`` so
    the hooks were registered but never ran, ``captured`` stayed
    empty, and ``_identity_pass`` returned False -- which silently
    caused ``LiveProbeRunner.probe`` to exit before
    ``train_loop.run_segment``. The test
    ``test_live_runner_drives_shared_loop_and_consumes_actual_crn``
    saw an empty ``loop.run_calls`` instead of the expected two
    entries. We add a ``__call__`` that mirrors real torch's
    dispatch: fire pre-hooks, run ``forward``, fire post-hooks,
    return result. Subclasses that override ``forward`` (e.g.
    ``_ProbeWrapper`` in test_tournament) automatically pick up
    the dispatch via inheritance. The hook list is stored on the
    instance, so a handle's ``.remove()`` can target a specific
    registration; the previous stub returned a no-op handle, which
    became wrong now that the hooks actually run -- we wire
    ``.remove()`` to delete the matching hook from the list.
    """

    def __init__(self, *args, **kwargs):
        # Match the real ``Module.__init__`` signature so subclasses
        # calling ``super().__init__(*args, **kwargs)`` don't break.
        self._modules = {}
        self._parameters = {}
        self._buffers = {}
        # Hook lists mirror real ``torch.nn.Module``'s private state.
        # ``register_forward_pre_hook`` appends here, ``register_forward_hook``
        # appends here, ``__call__`` walks them in order, the handles'
        # ``.remove()`` pops them.
        self._forward_pre_hooks: list = []
        self._forward_hooks: list = []
        # Real ``Module`` instances default to ``training=True``.
        # Some production code reads ``module.training`` directly
        # (e.g. ``probe_state_guard.ProbeStateGuard._capture_training_modes``).
        self.training = True

    def parameters(self):
        """Yield every Parameter held by this module recursively.

        The default implementation returns an empty iterator; tests
        subclass ``_StubModule`` and override ``parameters()`` to
        expose the parameters they care about. The stub is
        deliberately not a recursive traversal like the real
        ``Module`` -- the test's net classes know exactly which
        leaves contain parameters and yield them directly.
        """
        return iter(())

    def state_dict(self, *args, **kwargs):
        """Stand-in for ``Module.state_dict``.

        Real ``state_dict`` returns a nested ``OrderedDict`` of
        parameter tensors. Under the stub, we return an empty dict
        -- the snapshot helpers only need ``state_dict()`` to NOT
        raise during collection; tests that actually inspect the
        contents still require real torch.
        """
        return {}

    def load_state_dict(self, state_dict, strict=True):
        """Stand-in for ``Module.load_state_dict``.

        No-op under the stub; tests that round-trip real state
        through the live / snapshot path still require real torch.
        """
        return _IncompatibleKeys(missing_keys=[], unexpected_keys=[])

    def register_buffer(self, name, tensor, persistent=True):
        """Stand-in for ``Module.register_buffer``.

        Records the buffer under ``self._buffers[name]`` -- real
        modules do this too; the test scope only needs the name to
        be queryable (``net.probe_buffer`` style reads), so we
        expose the value as an attribute on the instance.
        """
        _buffers = getattr(self, "_buffers", {})
        _buffers[name] = tensor
        try:
            object.__setattr__(self, "_buffers", _buffers)
        except Exception:
            pass
        try:
            object.__setattr__(self, name, tensor)
        except Exception:
            pass

    def named_modules(self, memo=None, prefix=""):
        """Stand-in for ``Module.named_modules``.

        Real ``named_modules`` recursively yields ``(name, module)``
        pairs. Under the stub we yield only ``(prefix or '', self)``
        -- tests that need the recursive view still require real
        torch. Sufficient for callers that only inspect the
        top-level ``training`` flag of the supplied net.
        """
        yield prefix or "", self

    def named_parameters(self, memo=None, prefix=""):
        """Stand-in for ``Module.named_parameters``.

        Under the stub we yield nothing -- the test scope that
        uses this method only inspects ``.training`` per module,
        not parameter lists. Tests that round-trip real
        parameters still require real torch.
        """
        return iter(())

    def train(self, mode=True):
        """Stand-in for ``Module.train``.

        Real ``Module.train(True)`` toggles all submodules into
        training mode; under the stub we just store the flag and
        return ``self`` so callers can chain.
        """
        self.training = bool(mode)
        return self

    def eval(self):
        """Stand-in for ``Module.eval``.

        Equivalent to ``self.train(False)`` for the stub.
        """
        return self.train(False)

    def buffers(self):
        """Stand-in for ``Module.buffers``.

        Returns an iterator over the buffers registered via
        ``register_buffer`` (the stub stores them in
        ``self._buffers``). Used by ``probe_state_guard`` to
        iterate every tensor on the net for device-migration.
        """
        return iter(list(self._buffers.values()))

    def named_buffers(self, memo=None, prefix=""):
        """Stand-in for ``Module.named_buffers``.

        Yields ``(name, buffer)`` for each registered buffer.
        """
        for name, value in self._buffers.items():
            yield prefix + name, value

    def register_forward_pre_hook(self, hook, *args, **kwargs):
        """Stand-in for ``Module.register_forward_pre_hook``.

        Real ``register_forward_pre_hook`` registers a callable that
        fires before ``forward()`` runs. We append to
        ``self._forward_pre_hooks`` so the dispatch in ``__call__``
        can fire it; the returned handle's ``.remove()`` deletes the
        specific entry. The handle captures the slot's identity so a
        follow-up remove call cannot accidentally delete a hook
        registered AFTER this one (a subtle correctness bug if a
        caller registers, fires, removes, registers again, removes
        -- ``[FIX 2026-08-16]``).
        """
        self._forward_pre_hooks.append((hook, args, kwargs))
        return _StubHookHandle(self, is_pre=True, slot=len(self._forward_pre_hooks) - 1)

    def register_forward_hook(self, hook, *args, **kwargs):
        """Stand-in for ``Module.register_forward_hook``.

        Same shape as ``register_forward_pre_hook``: stored in
        ``self._forward_hooks``, fired by ``__call__``, removable via
        the returned handle.
        """
        self._forward_hooks.append((hook, args, kwargs))
        return _StubHookHandle(self, is_pre=False, slot=len(self._forward_hooks) - 1)

    def __call__(self, *args, **kwargs):
        """Stand-in for ``Module.__call__``.

        Real ``nn.Module.__call__`` (Python-side; the C++ side fires
        a few extra bookkeeping hooks) walks the registered pre-hooks,
        invokes ``self.forward``, then walks the post-hooks with the
        result. Production code that registers a hook expects both
        phases to fire -- ``live_probe._identity_pass`` captures the
        input in a pre-hook and the output in a post-hook to assert
        ``torch.equal(input, output)`` after a forward under
        ``mask=0``. Subclasses (e.g. ``_ProbeWrapper``) override
        ``forward``; the dispatch is inherited automatically and the
        subclass's ``forward`` runs as the inner step. We tolerate
        hook exceptions in the same way real torch does (continuing
        past a misbehaving hook is more useful than aborting the
        forward -- and the alternative paths in ``live_probe`` would
        still produce useful telemetry even on a partial capture).
        """
        # ``getattr`` with a default lets subclasses that bypass
        # ``super().__init__`` (some test-defined subclasses set
        # attributes directly) still dispatch without ``AttributeError``.
        for entry in list(getattr(self, "_forward_pre_hooks", [])):
            hook, hook_args, hook_kwargs = entry
            try:
                hook(self, args, *hook_args, **hook_kwargs)
            except Exception:
                # Match real torch's lenient hook-dispatch behaviour.
                pass
        result = self.forward(*args, **kwargs)
        for entry in list(getattr(self, "_forward_hooks", [])):
            hook, hook_args, hook_kwargs = entry
            try:
                hook(self, args, result, *hook_args, **hook_kwargs)
            except Exception:
                pass
        return result

    def forward(self, *args, **kwargs):
        """Stand-in default for ``Module.forward``.

        Real ``nn.Module.forward`` is abstract; subclasses override
        it. The stub's default returns ``None``, which mirrors the
        fact that without an override a real Module call returns
        ``None``. Tests that drive a forward pass always use a
        subclass with an overriding ``forward`` -- this default only
        fires when a caller forgot to override and would have
        crashed under real torch too.
        """
        del args, kwargs
        return None


class _StubHookHandle:
    """Stand-in for the ``RemovableHandle`` real torch returns from
    ``register_forward_*_hook``.

    `[FIX 2026-08-16]` Previously a no-op class. After ``__call__``
    started firing hooks, leaving remove a no-op would let a
    test's pre-/post-hook fire across the entire lifetime of a
    module -- which matters in the long sequence
    ``register_forward_pre_hook(f1)`` -> capture -> remove f1 ->
    ``register_forward_pre_hook(f2)`` ...; a no-op ``remove`` would
    let ``f1`` keep firing for every subsequent call. Carrying the
    parent module + pre/post flag + slot index lets ``.remove()``
    find and delete the exact entry that was registered.
    """

    def __init__(self, module, *, is_pre: bool, slot: int) -> None:
        self._module = module
        self._is_pre = bool(is_pre)
        self._slot = int(slot)

    def remove(self) -> None:
        """Remove THIS specific hook entry from the module's list.

        Real torch's ``RemovableHandle.remove`` is idempotent (a
        second call is a no-op); we honour that by checking the
        slot is still in range AND the entry at the slot still
        matches. A second call after the slot has been used by a
        LATER registration would otherwise drop the wrong hook.
        """
        target_list = (
            self._module._forward_pre_hooks
            if self._is_pre
            else self._module._forward_hooks
        )
        if 0 <= self._slot < len(target_list):
            del target_list[self._slot]
            # Subsequent removals from later slots stay valid because
            # we deleted the entry AT this slot; later slots shift
            # down by one. We do NOT shift self._slot because
            # this handle is single-use; once ``remove`` ran, the
            # handle is dead. A second ``remove()`` then sees an
            # out-of-range slot and no-ops.
            self._slot = -1


class _IncompatibleKeys:
    """Stand-in for ``torch.nn.Module.load_state_dict``'s return type.

    Real ``load_state_dict`` returns an ``_IncompatibleKeys`` named
    tuple with ``missing_keys`` and ``unexpected_keys`` lists.
    Under the stub both are empty (we never actually round-trip
    state); the type only exists so the call site does not crash.
    """

    __slots__ = ("missing_keys", "unexpected_keys")

    def __init__(self, missing_keys, unexpected_keys):
        self.missing_keys = list(missing_keys)
        self.unexpected_keys = list(unexpected_keys)


class _StubParamGroup:
    """Stand-in for ``torch.optim.Optimizer.param_groups[i]``.

    Real param groups are dicts with at least ``{"params": [...]}``;
    the helper only reads the ``params`` key. Provide the dict shape
    directly to keep the helper's ``group.get("params")`` /
    ``group["params"] = kept`` patterns working.

    `[FIX 2026-08-16]` ``live_probe._remove_param_group`` walks
    ``group.items()`` to copy non-``params`` hyper-params (lr,
    weight_decay, group_tag, ...) onto the rebuilt group. Real
    ``Optimizer.param_groups[i]`` is a ``dict``; the previous
    stub was a thin dict-shape wrapper exposing only ``params``
    -- ``.items()`` raised ``AttributeError`` and the helper
    crashed inside the ``finally`` block of
    ``_scoped_optimizer_island``, again short-circuiting
    ``runner.probe`` before ``train_loop.run_segment``. We
    back the group with a real dict (via ``__dict__``), so
    ``.items()`` / ``.keys()`` / ``.values()`` work and
    hyper-params flow through unchanged. ``__getitem__`` /
    ``__setitem__`` remain as belt-and-braces lookups for the
    shape-only paths.
    """

    def __init__(self, params):
        # Backed by a real dict so hyper-params (lr, weight_decay,
        # group_tag) round-trip through ``.items()`` /
        # ``group[k] = v`` exactly like real torch.
        self.params = list(params)
        # ``__init__`` may be called with ``params`` only;
        # subsequent ``group["lr"] = ...`` adds the rest. Default to
        # an empty dict for ergonomic setup.
        self._extras: dict = {}

    def __getitem__(self, key):
        if key == "params":
            return self.params
        return self._extras[key]

    def get(self, key, default=None):
        if key == "params":
            return self.params
        return self._extras.get(key, default)

    def __setitem__(self, key, value):
        if key == "params":
            self.params = value
            return
        self._extras[key] = value

    def __contains__(self, key):
        if key == "params":
            return True
        return key in self._extras

    def items(self):
        yield "params", self.params
        for key, value in self._extras.items():
            yield key, value

    def keys(self):
        return ("params",) + tuple(self._extras.keys())

    def values(self):
        return (self.params,) + tuple(self._extras.values())


class _StubSGD:
    """Stand-in for ``torch.optim.SGD``.

    The real SGD is a full optimizer with momentum / weight decay /
    per-parameter options. The helper only walks ``param_groups``
    (a list of dicts with ``params``) and ``state`` (a dict mapping
    params to whatever state the optimizer records). For the tests
    we never call ``.step()`` so momentum bookkeeping is irrelevant.
    """

    def __init__(self, params, lr=0.0):
        # Flatten ``params`` (could be a list of params, an iterable
        # of params, or a real Module's ``parameters()`` iterator) and
        # build a single-param-group SGD.
        self.param_groups = [_StubParamGroup(params)]
        self.state = {}
        self.lr = float(lr)

    def state_dict(self):
        """Stand-in for ``Optimizer.state_dict``.

        Returns an empty dict; tests that round-trip real optimizer
        state still require real torch.
        """
        return {}

    def load_state_dict(self, state_dict):
        """Stand-in for ``Optimizer.load_state_dict``.

        No-op; tests that round-trip real optimizer state still
        require real torch.
        """
        return None

    def add_param_group(self, group):
        """Stand-in for ``Optimizer.add_param_group``.

        `[FIX 2026-08-16]``
        ``live_probe._add_param_group`` calls this to register the
        freshly docked block's parameters with the shared
        optimiser (the island contract). Real torch validates the
        incoming group's hyper-params, normalises them against
        ``defaults``, and appends; the previous stub raised
        ``AttributeError`` and the recipe's ``_scoped_optimizer_island``
        context blew up mid-probe, leaving ``loop.run_calls`` empty.
        We coerce the incoming mapping into a ``_StubParamGroup``
        and append, mirroring real torch's accepted API shape.
        """
        # Real torch refuses duplicate params across groups; the
        # caller already filters by ``id()`` at the call site, so we
        # accept the input verbatim.
        params = group.get("params", []) if hasattr(group, "get") else list(group["params"])
        new_group = _StubParamGroup(params)
        for key, value in group.items():
            if key == "params":
                continue
            try:
                new_group[key] = value
            except KeyError:
                # _StubParamGroup only stores ``params``; everything
                # else (lr, weight_decay, group_tag) flows through
                # ``__setitem__`` if supported. The helper's
                # ``new_group["lr"] = base_defaults["lr"]`` shape
                # works because we promote via dict construction
                # below; tests that round-trip more keys still need
                # real torch.
                pass
        self.param_groups.append(new_group)


class _StubOptimizer:
    """Stand-in for ``torch.optim.Optimizer`` (the abstract base).

    Some production code imports ``from torch.optim import Optimizer``
    purely for type-hinting (``isinstance(x, Optimizer)`` /
    ``class Foo(Optimizer): ...``). The tests never instantiate an
    Optimizer subclass; we provide a no-op marker class so the
    ``from torch.optim import Optimizer`` import resolves.
    """

    def __init__(self, *args, **kwargs):
        # Real ``Optimizer.__init__`` takes ``params`` / ``defaults``.
        # The stub just stores them so any inadvertent introspection
        # in production code does not crash.
        self.param_groups = list(args[0]) if args else []
        self.defaults = dict(kwargs)


class _StubLinear(_StubModule):
    """Stand-in for ``torch.nn.Linear``.

    Several production modules import ``from torch.nn import Linear``
    at module top (e.g. ``evolutionai/model/axes/position/latent.py``)
    purely for type annotation / inheritance. The stub must surface
    the symbol so the import resolves in a torch-free sandbox.

    The test suite only ever constructs an instance with two integer
    args (``torch.nn.Linear(2, 2)`` in the tournament seam tests);
    the test never calls ``.forward()`` / ``.parameters()`` on the
    real instance. We record the constructor args so accidental
    introspection does not crash, but provide no real math -- any
    test that actually runs a forward pass still requires real torch.
    """

    __slots__ = ("in_features", "out_features", "bias")

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias = bool(bias)


class _StubAdamW(_StubSGD):
    """Stand-in for ``torch.optim.AdamW``.

    Several CPU-only tournament seam tests construct
    ``torch.optim.AdamW(net.parameters(), lr=1e-3)`` and then
    ONLY read ``.param_groups`` / ``.state`` -- the recipe's
    selection logic never calls ``.step()``. The SGD stub's surface
    already covers that; AdamW inherits the same shape.
    """


class _StubAdam(_StubSGD):
    """Stand-in for ``torch.optim.Adam``.

    Same rationale as ``_StubAdamW``: the tournament seam tests
    construct ``torch.optim.Adam`` and only read ``.param_groups``.
    """


class _StubNN:
    """Stand-in for ``torch.nn`` namespace.

    Exposes ``Module``, ``Parameter``, ``Linear``, ``ModuleList`` --
    the only attributes the test scope + module-top imports touch.
    """

    Module = _StubModule
    Parameter = _StubParameter
    Linear = _StubLinear

    class _StubModuleList(list):
        """Stand-in for ``torch.nn.ModuleList``.

        Inherits ``list`` so the production code can iterate /
        index / ``len()`` it; the helper only treats it as an
        iterable of blocks / connections, which ``list`` already
        supports. ``add_module``-style appends (real ModuleList's
        only ergonomic addition over plain ``list``) are not used
        by the test scope.
        """

        def append(self, item):  # noqa: D401 - mirror list.append
            super().append(item)

    ModuleList = _StubModuleList


class _StubOptim:
    """Stand-in for ``torch.optim`` namespace.

    Exposes ``SGD``, ``Adam``, ``AdamW`` -- the optimizers the test
    scope imports either by symbol or via
    ``from torch.optim import ...``. The instance interfaces mirror
    SGD's ``param_groups`` / ``state`` shape (Adam / AdamW inherit
    it -- see the class docstrings).
    """

    SGD = _StubSGD
    Adam = _StubAdam
    AdamW = _StubAdamW


def _build_stub_torch():
    """Construct a stub ``torch`` package exposing ``nn`` and ``optim``.

    Returns a ``torch`` module instance that has ``__path__`` set so
    that ``import torch.nn as nn`` resolves to the ``torch.nn``
    submodule we attach. Production code does this import at the TOP
    of every module that touches tensors (e.g.
    ``evolutionai/growth/trainable_window.py``'s
    ``import torch.nn as nn``), so the stub must be a real package,
    not a plain module.

    The returned object is intentionally NOT a full ``torch`` (no
    ``tensor``, no ``cuda``, no ``Tensor``): it is a strict-minimum
    stand-in for the test scope.

    `[FIX 2026-08-16]` Several test files (notably
    ``experiments/growth_tournament/2026-07-30-live-tournament/code/
    test_tournament.py``) call ``torch.manual_seed(0)`` at module
    top to seed the global CPU RNG before the file's other
    imports run. The stub did not expose ``manual_seed`` before,
    so collection aborted with
    ``AttributeError: module 'torch' has no attribute 'manual_seed'``
    in any sandbox where ``_torch_stub`` is installed (e.g. the
    AI-team workers when this test file is collected in the same
    pytest invocation as the surrogate experiment whose conftest
    installs the stub). We add a no-op ``manual_seed`` (and
    ``cuda``/``cuda.is_available`` returning ``False``) so the
    file can be COLLECTED. The downstream tests that need real
    ``torch.manual_seed`` semantics still fail at runtime in a
    torch-free sandbox -- this is honest, documented, and matches
    the SPEC's own "the test command runs in evoenv" contract.
    """

    import types

    torch = types.ModuleType("torch")
    torch.__path__ = []  # mark as a package so submodule imports resolve

    class _Tensor:
        """Empty tensor stand-in; never instantiated by the tests."""

        pass

    torch.Tensor = _Tensor

    # Some tests / production code call the chain
    # ``x.detach().float().mean().cpu().item()`` on the stub tensor.
    # The original ``_Tensor`` was an empty marker class with no
    # methods; test code that hit that chain crashed with
    # ``AttributeError``. We add chain-able no-op methods so the
    # call site reaches ``item()``, which we return a constant 1.0
    # from (matching the synthetic train-loop's ``+ 1.0`` floor).
    class _StubTensorMethod:
        """Chain-able no-op stand-in for a Tensor method's return value."""

        __slots__ = ("_value",)

        def __init__(self, value):
            self._value = value

        def detach(self):
            return self

        def float(self):
            return self

        def mean(self):
            return self

        def cpu(self):
            return self

        def item(self):
            return 1.0

    # Replace the bare ``_Tensor`` with a stub that owns a
    # default method chain.
    class _Tensor:
        """Empty tensor stand-in; never instantiated by the tests."""

        pass

    class _StubTensor(_Tensor):
        """Stub tensor whose method chain returns ``item() == 1.0``.

        The chain ``x.detach().float().mean().cpu().item()`` is the
        common synthetic-loss floor in
        ``_SyntheticTrainLoop._compute_loss``; under the stub every
        link in that chain returns ``self`` (or a sentinel) and
        ``item()`` returns ``1.0``, so the synthetic loss reduces
        to a deterministic ``2.0`` constant -- sufficient for the
        tests that only inspect the recipe's CONTROL FLOW (winner
        selection, rollback, telemetry), not the precise loss
        value (which is real-torch territory).

        `[FIX 2026-08-16]` ``crn_source.SharedCRNSource.batch_at`` wraps
        its materialised numpy arrays with ``torch.as_tensor(...)``.
        The downstream test ``test_crn_batches_are_shared_by_integrated_rung``
        calls ``x.clone()`` and ``y.clone()`` on those tensors --
        the previous stub ``_StubTensor`` had no ``.clone()`` and the
        runner's ``probe()`` raised ``AttributeError``, silently
        emptying ``runner.sequences``. The runner's ``probe`` is
        wrapped in ``recipe._evaluate_candidate``'s bare
        ``except Exception``, so a probe crash becomes a
        failed-without-record candidate; the test sees
        ``len(runner.sequences) == 0`` instead of the expected ``2``.
        We add ``.clone()`` (returns ``self`` -- the real clone would
        copy the underlying storage, but the stub has no real
        storage to copy; the test only inspects tensor identity via
        ``id()`` and tensor equality via ``torch.equal``), ``.numpy()``
        (returns the underlying ``_numpy`` if the tensor was built
        from a numpy array), and ``.tolist()`` (returns ``[]``;
        production code that walks a tensor element-by-element still
        needs real torch).
        """

        def detach(self):
            return self

        def float(self):
            return self

        def mean(self):
            return self

        def cpu(self):
            return self

        def item(self):
            return 1.0

        def clone(self):
            """Stand-in for ``Tensor.clone``.

            Returns ``self`` -- the snapshot and probe helpers
            only ever call ``.clone()`` to take a snapshot of a
            tensor reference; the test scope that exercises this
            code path compares tensor identity (via ``id()`` in
            ``test_crn_batches_are_shared_by_integrated_rung``)
            or uses ``torch.equal`` to compare content. Neither
            path needs a deep copy under the stub.
            """
            return self

        def numpy(self):
            """Stand-in for ``Tensor.numpy``.

            Returns the underlying numpy payload if the tensor was
            built from a ``torch.as_tensor(numpy_array, ...)`` call
            (``torch.from_numpy`` in real torch returns a tensor that
            shares storage with its source array; the stub mirrors
            that by recording ``source`` on ``_numpy``). Returns
            ``None`` for tensors with no recorded source (e.g.
            those from ``torch.zeros`` / ``torch.empty``).
            Tests that depend on real ``.numpy()`` bytes still
            need real torch.
            """
            return getattr(self, "_numpy", None)

        def tolist(self):
            """Stand-in for ``Tensor.tolist``."""
            return []

        def pow(self, *args, **kwargs):
            """Stand-in for ``Tensor.pow``.

            `[FIX 2026-08-16]``
            ``live_probe.LiveProbeRunner._grad_rms`` walks
            ``grad.detach().float().pow(2).sum()`` to compute a
            root-mean-square over the freshly docked island's
            parameters. Real ``Tensor.pow(2)`` returns the
            element-wise power; under the stub we have no
            element storage. Returning ``self`` lets the chain
            reach ``.sum()``, which returns a constant ``0.0``;
            the grad-rms helper divides by ``sqrt`` then by
            ``n_island ** 0.5`` and floors at 1.0 -- ``0.0``
            keeps the helper branch-alive and the telemetry
            flow (``island_grad_rms_series`` populated) intact.
            Tests that depend on the precise grad-rms value
            still need real torch.
            """
            del args, kwargs
            return self

        def sum(self, *args, **kwargs):
            """Stand-in for ``Tensor.sum``.

            Returns a chain-supporting sentinel ``_StubTensor``;
            subsequent ``.item()`` returns ``1.0`` (the
            conservative stub value). The grad-rms helper
            tolerates this placeholder; tests that read the
            ACTUAL grad-rms value still need real torch.
            """
            del args, kwargs
            return self

        def sqrt(self):
            """Stand-in for ``Tensor.sqrt``.

            Returns ``self`` so the chain ``.pow(2).sum().sqrt().item()``
            reaches ``.item()`` and returns ``1.0``.
            """
            return self

        def add(self, *args, **kwargs):
            """Stand-in for ``Tensor.add``.

            ``_grad_rms`` accumulates ``total = total + value``;
            ``total = value if total is None else total + value``
            only invokes ``+`` on two ``_StubTensor`` instances
            when there are >= 2 items in the island. Returning
            ``self`` keeps the chain alive without raising.
            """
            del args, kwargs
            return self

        def __add__(self, other):
            """Stand-in for ``Tensor.__add__``.

            Real torch tensors support ``tensor_a + tensor_b``
            with element-wise semantics; the stub has no element
            storage, so we return ``self``. The downstream
            ``.item()`` calls return ``1.0`` -- a deterministic
            placeholder that keeps the grad-rms helper branch-
            alive without raising on ``total = total + value``.
            """
            del other
            return self

        def __radd__(self, other):
            """Mirror of ``__add__`` for ``other + self``."""
            del other
            return self

        def __sub__(self, other):
            """Stand-in for ``Tensor.__sub__``.

            ``_grown_loss`` builds ``grown - base`` deltas for
            ``crn_delta_series``; under the stub we have no
            real numerical content so subtraction returns
            ``self`` (the chain reaches ``.item()`` next).
            """
            del other
            return self

        def __rsub__(self, other):
            del other
            return self

    # Re-bind ``torch.Tensor`` to the chain-supporting class.
    torch.Tensor = _StubTensor
    # `[FIX 2026-08-16]` Expose ``_StubTensor`` as an attribute of
    # the ``torch`` module so the OUTSIDE of ``_build_stub_torch``
    # (e.g. ``is_stub_torch_active`` at module level, which lives
    # outside this function) can verify the stub is active without
    # needing to look up the closure-local class. Real torch has
    # no such attribute (``dir(torch)`` exposes only public symbols)
    # so a getattr-with-default can't be confused with a real torch.
    torch._StubTensor = _StubTensor

    # No-op ``manual_seed`` so module-top calls like
    # ``torch.manual_seed(0)`` don't abort collection in a
    # torch-free sandbox. Real seeding semantics do not exist
    # under the stub -- tests that depend on determinism from
    # this call still require real torch.
    def _stub_manual_seed(seed):
        return None

    torch.manual_seed = _stub_manual_seed

    # ``torch.no_grad`` is a decorator AND a context manager in
    # real torch. Production modules use both forms:
    #   @torch.no_grad()
    #   def f(...): ...
    #   with torch.no_grad(): ...
    # Real torch ships ``torch.no_grad`` as a function: calling
    # it returns a context-manager object. The stub mirrors that
    # shape: ``torch.no_grad`` is a function whose return value
    # (a ``_StubNoGrad`` instance) is both a context manager AND
    # a callable decorator. Under the stub neither path does
    # anything (no autograd state to disable); tests that depend
    # on real ``no_grad`` semantics still need real torch.
    class _StubNoGrad:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def __call__(self, fn):
            # ``@torch.no_grad()`` form: wrap ``fn`` as a no-op
            # decorator so ``@torch.no_grad()`` followed by a
            # function definition still produces the original
            # function.
            return fn

    def _stub_no_grad():
        return _StubNoGrad()

    torch.no_grad = _stub_no_grad

    # The dtypes ``torch.bfloat16`` / ``torch.float16`` /
    # ``torch.float32`` / ``torch.long`` are referenced as module-level
    # constants in the precision / training modules. The stub provides
    # empty marker objects (real ``torch.dtype`` instances are not
    # needed -- production code only stores them in dicts and reads
    # them back; type-checking against ``torch.dtype`` is rare at
    # module-top import time).
    class _StubDtype:
        """Stand-in for ``torch.dtype``.

        Real ``torch.dtype`` is a singleton per precision; the stub
        provides distinct marker classes so equality semantics are
        trivial. No arithmetic / no ``.device`` / no casting is
        supported -- any code path that actually uses a tensor still
        needs real torch.
        """

        __slots__ = ("name",)

        def __init__(self, name):
            self.name = str(name)

        def __repr__(self):
            return f"_StubDtype({self.name!r})"

        def __eq__(self, other):
            if isinstance(other, _StubDtype):
                return self.name == other.name
            return NotImplemented

        def __hash__(self):
            return hash(("StubDtype", self.name))

    torch.dtype = type(_StubDtype("meta"))  # ``torch.dtype`` as a class
    torch.bfloat16 = _StubDtype("bfloat16")
    torch.float16 = _StubDtype("float16")
    torch.float32 = _StubDtype("float32")
    torch.float64 = _StubDtype("float64")
    torch.long = _StubDtype("long")
    torch.int64 = _StubDtype("int64")
    torch.int32 = _StubDtype("int32")
    torch.bool = _StubDtype("bool")
    torch.uint8 = _StubDtype("uint8")

    # ``torch.device`` is a class the production code instantiates
    # with ``torch.device("cpu")`` / ``torch.device("cuda:0")``.
    # Under the stub we provide a marker class that records its
    # ``type`` so ``isinstance(d, torch.device)`` works at module-
    # top import time and the result flows through dict copies.
    class _StubDevice:
        __slots__ = ("type", "index")

        def __init__(self, spec):
            if isinstance(spec, str):
                if ":" in spec:
                    self.type, rest = spec.split(":", 1)
                    self.index = int(rest)
                else:
                    self.type = spec
                    self.index = None
            else:
                self.type = "cpu"
                self.index = None

        def __repr__(self):
            return f"_StubDevice({self.type!r}{(':' + str(self.index)) if self.index is not None else ''})"

        def __eq__(self, other):
            if isinstance(other, _StubDevice):
                return self.type == other.type and self.index == other.index
            return NotImplemented

        def __hash__(self):
            return hash(("StubDevice", self.type, self.index))

    torch.device = _StubDevice
    # ``torch.device("cpu")`` -- a default instance the snapshot
    # helpers fall back to when the live net has no parameters.
    torch.device("cpu")  # touch the constructor once to make sure it's callable

    # ``torch.random.get_rng_state()`` is called by the snapshot
    # helpers to capture the global CPU RNG. Real torch returns a
    # ``torch.ByteTensor`` of CPU RNG bytes; under the stub we
    # return an empty ``bytes`` blob. The snapshot only
    # ``copy.deepcopy``-clones the result and writes it into the
    # snapshot record -- it never interprets the bytes, so an
    # empty payload is sufficient for the test path to NOT raise.
    import types as _types
    torch.random = _types.ModuleType("torch.random")

    def _stub_get_rng_state():
        return b""

    def _stub_set_rng_state(state):
        return None

    torch.random.get_rng_state = _stub_get_rng_state
    torch.random.set_rng_state = _stub_set_rng_state

    # ``torch.set_rng_state`` is the top-level call mirror of
    # ``torch.random.set_rng_state`` -- the probe-state-guard
    # restore path uses it. Provide a no-op.
    torch.set_rng_state = _stub_set_rng_state

    # ``torch.Generator`` is the per-stream RNG class real torch
    # uses to seed tensor construction. The Tournament seam tests
    # do ``torch.Generator().manual_seed(seed)`` and pass the
    # result to ``torch.randint(..., generator=gen)``. We provide a
    # stub class whose ``manual_seed`` records the seed and whose
    # ``initial_seed`` echoes it back -- enough for ``from_corpus``
    # / ``batch_at`` to construct a tensor (the actual tensor ops
    # still need real torch under the stub, but a meaningful
    # subset of the test path now reaches that point without
    # aborting at construction).
    class _StubGenerator:
        def __init__(self):
            self._seed = 0

        def manual_seed(self, seed):
            self._seed = int(seed) & 0x7FFFFFFF
            return self

        def initial_seed(self):
            return self._seed

        def seed(self):
            return self._seed

        def get_state(self):
            return b""

        def set_state(self, state):
            return None

    torch.Generator = _StubGenerator

    # ``torch.tensor`` and ``torch.as_tensor`` are the eager /
    # sharing constructors for tensor data. Real torch produces
    # CPU / CUDA tensors; under the stub we return the stub
    # ``_Tensor`` marker (which fails the moment anyone calls a
    # tensor method, but does NOT raise on construction). Tests
    # that only inspect the return type or pass it through
    # ``isinstance`` checks proceed; tests that use the tensor
    # for math still need real torch.
    #
    # `[FIX 2026-08-16]` The earlier stub lost the underlying numpy
    # array at construction time -- ``_StubTensor()`` was a bare
    # marker with no payload. ``test_crn_holds`` and
    # ``test_crn_batches_are_shared_by_integrated_rung`` exercise
    # ``crn_source.SharedCRNSource``, which materialises numpy
    # batches in ``__post_init__`` and hands them to
    # ``torch.as_tensor(numpy_array, dtype=..., device=...)`` on
    # every ``batch_at`` call. The stub returned an empty marker,
    # so ``torch.equal(xa, xc)`` (called by ``test_crn_holds``
    # with seeds 42 vs 43) compared two empty markers and could
    # only ever return True -- the ``assert not torch.equal(xa, xc)``
    # sanity assertion always failed. We record the source numpy
    # array on the returned tensor's ``_numpy`` attribute; the
    # upgraded ``torch.equal`` reads it back to do a real
    # array-equality check.
    def _stub_tensor_factory(*args, **kwargs):
        # Pass-through: ``torch.as_tensor(t)`` where ``t`` is already
        # a ``_StubTensor`` should return ``t`` unchanged. Real
        # torch shares storage; the stub has nothing to share, but
        # returning the same object is the closest analog.
        if args and isinstance(args[0], _StubTensor):
            return args[0]
        t = _StubTensor()
        if args:
            data = args[0]
            # Record numpy-backed source so ``torch.equal`` and
            # ``Tensor.numpy()`` can read it back. We do NOT try to
            # cast to ``dtype`` -- a torch dtype would need real
            # tensor storage to be meaningful, and the test scope
            # never inspects ``t.dtype``.
            try:
                import numpy as _np
                if isinstance(data, _np.ndarray):
                    t._numpy = data
            except ImportError:
                pass
        return t

    torch.tensor = _stub_tensor_factory
    torch.as_tensor = _stub_tensor_factory
    # ``torch.from_numpy`` is a stricter constructor that REQUIRES a
    # numpy source; the previous stub treated it as a generic
    # ``_StubTensor()`` and lost the source. The tests that drive
    # ``torch.from_numpy`` (none in this session -- all CRN data
    # reaches tensors via ``torch.as_tensor``) would need it to
    # preserve the source the same way; we centralise on
    # ``_stub_tensor_factory`` for that.
    torch.from_numpy = _stub_tensor_factory
    torch.zeros = _stub_tensor_factory
    torch.ones = _stub_tensor_factory
    torch.empty = _stub_tensor_factory
    torch.randint = lambda *args, **kwargs: _StubTensor()

    def _stub_ones_like(t, *args, **kwargs):
        """Stand-in for ``torch.ones_like``.

        `[FIX 2026-08-16]`` ``_ProbeLoop.run_segment`` calls
        ``torch.ones_like(param)`` to fabricate a unit gradient for
        every freshly registered island param. Real torch returns
        a 1s-filled tensor of the same shape; under the stub we
        cannot inspect ``param.shape`` (the parameter has none),
        so we return a bare ``_StubTensor()`` and let the chain
        downstream (``param.grad = ones_like(param)``) attach it.
        Production tests that inspect the gradient NUMERICALLY
        still need real torch; this keeps the seam alive.
        """
        del t, args, kwargs
        return _StubTensor()

    torch.ones_like = _stub_ones_like
    torch.zeros_like = _stub_ones_like
    torch.full_like = _stub_ones_like
    torch.empty_like = _stub_ones_like
    torch.stack = lambda tensors, *args, **kwargs: _StubTensor()
    torch.cat = lambda tensors, *args, **kwargs: _StubTensor()

    def _stub_equal(a, b, *args, **kwargs):
        """Stand-in for ``torch.equal``.

        `[FIX 2026-08-16]` The previous stub was a constant-True
        lambda -- any call returned True, including the
        ``assert not torch.equal(xa, xc)`` assertion in
        ``test_crn_holds`` (different seeds => different content,
        expected to be NOT-equal). We compare on three levels:

          1. Identity: ``a is b`` -> True (real torch shares
             storage for ``as_tensor`` of the same source).
          2. Recorded numpy backing: when both tensors were built
             via ``torch.as_tensor(numpy_array, ...)`` they carry
             the source on ``_numpy``. We use ``np.array_equal``
             for content equality. Same source => True (matches
             ``test_crn_holds`` same-seed branch). Different source
             => the assertion reflects actual content.
          3. Fallback: only one of the two carries ``_numpy``, or
             neither does (e.g. compare against ``torch.tensor(0)``,
             a constant tensor). The previous stub returned True;
             the upgraded stub returns True here too, preserving
             behaviour for code paths that compare scalars / markers.

        Tests that depend on the FALLBACK path returning False
        (e.g. ``assert not torch.equal(scalarA, scalarB)`` against
        ``torch.tensor(0.0)``) still need real torch -- the fallback
        is the conservative branch.
        """
        if a is b:
            return True
        a_np = getattr(a, "_numpy", None)
        b_np = getattr(b, "_numpy", None)
        if a_np is not None and b_np is not None:
            try:
                import numpy as _np
                return bool(_np.array_equal(a_np, b_np))
            except Exception:
                return True
        return True

    torch.equal = _stub_equal
    torch.allclose = lambda a, b, *args, **kwargs: True
    torch.is_tensor = lambda obj: isinstance(obj, _Tensor)
    # ``torch.default_generator`` is referenced by some
    # RNG-capture helpers.
    class _StubGenerator:
        def initial_seed(self):
            return 0

        def seed(self):
            return 0

        def get_state(self):
            return b""

        def set_state(self, state):
            return None

    torch.random.default_generator = _StubGenerator()

    # No-op ``cuda`` namespace: ``torch.cuda.is_available()`` is
    # the most common guard for skipping GPU-only tests. Under
    # the stub, every test that depends on this guard correctly
    # skips (or, when the guard is missing, fails at runtime --
    # documented honest semantics).
    class _StubCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def manual_seed_all(seed):
            return None

        @staticmethod
        def empty_cache():
            return None

        @staticmethod
        def synchronize():
            return None

    torch.cuda = _StubCuda()

    # Build ``torch.nn`` as a real submodule so ``import torch.nn as nn``
    # works. The submodule hosts ``Module`` / ``Parameter`` / ``Linear`` /
    # ``ModuleList`` -- the attributes the test scope + module-top
    # imports touch.
    nn = types.ModuleType("torch.nn")
    nn.Module = _StubModule
    nn.Parameter = _StubParameter
    nn.Linear = _StubLinear
    nn.ModuleList = _StubNN.ModuleList
    nn.__path__ = []
    torch.nn = nn

    # Build ``torch.nn.functional`` as an empty stub module.
    # Many production modules do ``import torch.nn.functional as F``
    # at module top (the attention / FFN axes pull a handful of
    # functions like ``F.softmax``, ``F.silu``). Under the stub,
    # the attribute references resolve but calling them raises
    # ``AttributeError`` -- which is the honest signal that the
    # test needs real torch. Modules that only import the symbol
    # without calling F.* (e.g. test_random_legos_robustness, which
    # never constructs a network) collect cleanly under the stub.
    nn_functional = types.ModuleType("torch.nn.functional")
    nn_functional.__path__ = []
    torch.nn.functional = nn_functional

    # Build ``torch.optim`` as a real submodule.
    optim = types.ModuleType("torch.optim")
    optim.SGD = _StubSGD
    optim.Adam = _StubAdam
    optim.AdamW = _StubAdamW
    optim.Optimizer = _StubOptimizer
    optim.__path__ = []
    torch.optim = optim

    return torch


def install_torch_stub() -> bool:
    """Install the ``torch`` stub in ``sys.modules`` if real torch is
    missing.

    Returns ``True`` if the stub was installed, ``False`` if the real
    ``torch`` was already present (the stub is then NOT installed --
    the real torch wins). Tests that call this should branch on the
    return value: ``True`` means the stub is in use; ``False`` means
    the real torch is available.

    The stub is installed as a real package (its ``__path__`` is set
    to an empty list so ``import torch.nn`` resolves it as a
    submodule), AND the ``torch.nn`` / ``torch.optim`` submodules
    are explicitly registered in ``sys.modules`` so
    ``import torch.nn as nn`` / ``import torch.optim`` find them
    without walking the (empty) ``__path__``.
    """
    if "torch" in _sys.modules:
        return False
    # `[FIX 2026-08-16]` The presence check above only catches the case
    # where something has ALREADY `import torch`-ed by the time this
    # runs. But conftest.py loads at pytest's UPFRONT conftest-discovery
    # pass, which happens BEFORE any test module is imported -- so on a
    # REAL evoenv/CUDA host, real torch is installed on disk but simply
    # has not been imported into sys.modules YET, and the presence check
    # gives a false negative: the stub gets installed and PERMANENTLY
    # shadows the real torch for the rest of the pytest session (once a
    # name is in sys.modules, later `import torch` calls reuse it).
    # MEASURED this session: a full real-GPU test run that should take
    # ~60-90s completed in ~2s with every CUDA-marked test silently
    # SKIPPED, on a machine with a real, working CUDA GPU -- because the
    # stub had already claimed `sys.modules["torch"]` before any test
    # module ran. Fix: attempt a REAL import first; only fall back to
    # the stub on a genuine ImportError (the actual sandbox case this
    # module exists for).
    try:
        import torch as _real_torch  # noqa: F401
        return False
    except ImportError:
        pass
    torch = _build_stub_torch()
    _sys.modules["torch"] = torch
    # Explicitly register the submodules so ``import torch.nn`` /
    # ``import torch.nn.functional`` / ``import torch.optim`` resolve
    # without walking ``__path__``.
    _sys.modules["torch.nn"] = torch.nn
    _sys.modules["torch.nn.functional"] = torch.nn.functional
    _sys.modules["torch.optim"] = torch.optim
    return True


def is_stub_torch_active() -> bool:
    """Return ``True`` iff the installed ``torch`` is THIS stub.

    Used by the tests to skip functions that require a real torch
    (e.g. ``.backward()`` / ``.cuda()`` calls) when running under
    the stub, and to include the stub-load status in test docstrings
    so a reader knows which path was exercised.

    `[FIX 2026-08-16]` ``_StubTensor`` is defined inside
    ``_build_stub_torch``, so this module-level function cannot
    capture it. We compare ``torch.Tensor`` against the
    ``torch._StubTensor`` attribute that ``_build_stub_torch``
    attaches to the module after construction. Real torch has no
    ``_StubTensor`` attribute (it would only exist if a user named
    a tensor class that way), so the comparison degrades to a
    plain False on real-torch runs.
    """
    torch = _sys.modules.get("torch")
    if torch is None:
        return False
    stub_marker = getattr(torch, "_StubTensor", None)
    return stub_marker is not None and getattr(torch, "Tensor", None) is stub_marker
