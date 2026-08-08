"""Probe state guard -- the tournament's byte-exact rollback seam.

``StateStoreImpl.capture`` (plan §3.5) covers the network +
optimiser + scaler + CPU RNG. Its own docstring
(``evolutionai/growth/snapshot.py:119-121``) says CUDA RNG is
"split per-device and not included; callers that need CUDA-RNG
rollback must capture and restore per-device state separately."
Scheduler + sampler cursor are also not captured.

The tournament must byte-exactly restore the union of all of these
so a probe never leaks candidate ``n``'s state into candidate
``n+1``. ``ProbeStateGuard`` is the tournament's thin wrapper that
captures / restores:

  * ``StateStoreImpl.capture`` (net + optim + scaler + CPU RNG);
  * per-device CUDA RNG (``torch.cuda.get_rng_state_all()`` /
    ``set_rng_state_all()``) -- skipped on a CPU-only run;
  * the train loop's sampler RNG state (``train_loop.rng_state()``
    / ``set_rng_state(state)``) -- the corpus cursor, byte-exact;
  * the optimiser's lr-schedule (``scheduler.state_dict()`` /
    ``load_state_dict(...)``) -- when one is wired. Optional: a
    ``None`` schedule is fine.

The acceptance test hashes the union of all five pieces and
asserts it is identical before vs after a full tournament. Any
piece not captured IS NOT HASHED -- the test would fail loudly
instead of silently skipping a piece that leaks.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch

from evolutionai.core.interfaces.snapshot import StateStore
from evolutionai.core.types.records import Snapshot


@dataclass
class _GuardedSnapshot:
    """Bundle of capture-time state. CPU-only payload (safe to keep alive)."""
    base_snapshot: Snapshot
    cuda_rng_states: list | None
    cuda_rng_devices: list | None
    loop_rng_state: dict
    schedule_state: dict | None
    sampler_state: dict | None
    step_offset: int | None
    module_training_modes: dict[str, bool]


class ProbeStateGuard:
    """Capture / restore the union the live tournament must byte-round-trip.

    Usage:
        guard = ProbeStateGuard(state_store, train_loop, schedule=schedule)
        snap = guard.capture(net, optim, scaler=scaler)
        ... # run probes
        guard.restore(net, optim, snap, scaler=scaler, optim_factory=factory)

    The guard is deliberately NOT a ``StateStore`` subclass: it
    composes a ``StateStore`` rather than replacing it, so the
    production ``StateStoreImpl`` contract is unchanged. The
    composition-root wiring can keep building the production
    StateStore; the tournament wraps it.
    """

    def __init__(
        self,
        state_store: StateStore,
        train_loop: Any | None = None,
        schedule: Any | None = None,
        scaler: Any | None = None,
    ) -> None:
        self._state_store = state_store
        self._train_loop = train_loop
        self._schedule = (
            schedule
            if schedule is not None
            else getattr(train_loop, "schedule", None)
        )
        self._scaler = scaler

    def _capture_cuda_rng(self) -> tuple[list | None, list | None]:
        """Per-device CUDA RNG state. ``None`` on CPU-only runs."""
        if not torch.cuda.is_available():
            return None, None
        devices = list(range(torch.cuda.device_count()))
        states = [s.clone() for s in torch.cuda.get_rng_state_all()]
        if len(states) != len(devices):
            raise RuntimeError(
                "CUDA RNG capture returned a state count different from device_count"
            )
        return states, devices

    def _restore_cuda_rng(self, states: list | None, devices: list | None) -> None:
        if states is None or devices is None or not torch.cuda.is_available():
            return
        if len(states) != len(devices):
            raise RuntimeError(
                "CUDA RNG restore received a state count different from devices"
            )
        # ``set_rng_state_all`` restores the same device-indexed list
        # returned by ``get_rng_state_all``. The device list is retained
        # separately for the guard hash and count validation.
        torch.cuda.set_rng_state_all(states)

    def _capture_loop_rng(self) -> dict:
        """Train loop's sampler RNG state. Empty dict when no loop / stub loop."""
        if self._train_loop is None:
            return {}
        rng_state = getattr(self._train_loop, "rng_state", None)
        if not callable(rng_state):
            return {}
        try:
            return copy.deepcopy(rng_state())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("failed to capture the train-loop RNG state") from exc

    def _restore_loop_rng(self, state: dict) -> None:
        if not state or self._train_loop is None:
            return
        setter = getattr(self._train_loop, "set_rng_state", None)
        if not callable(setter):
            raise RuntimeError(
                "captured train-loop RNG state but the live loop cannot restore it"
            )
        setter(copy.deepcopy(state))

    def _capture_step_offset(self) -> int | None:
        if self._train_loop is None:
            return None
        value = getattr(self._train_loop, "_step_offset", None)
        return int(value) if value is not None else None

    def _restore_step_offset(self, value: int | None) -> None:
        if value is None or self._train_loop is None:
            return
        setter = getattr(self._train_loop, "set_step_offset", None)
        if callable(setter):
            setter(int(value))
            return
        if hasattr(self._train_loop, "_step_offset"):
            self._train_loop._step_offset = int(value)
            return
        raise RuntimeError(
            "captured train-loop step offset but the live loop cannot restore it"
        )

    def _corpus(self) -> Any | None:
        if self._train_loop is None:
            return None
        return getattr(self._train_loop, "corpus", None)

    def _capture_sampler(self) -> dict | None:
        corpus = self._corpus()
        getter = getattr(corpus, "get_sampler_state", None)
        if not callable(getter):
            return None
        return copy.deepcopy(getter())

    def _restore_sampler(self, state: dict | None) -> None:
        if state is None:
            return
        corpus = self._corpus()
        setter = getattr(corpus, "set_sampler_state", None)
        if not callable(setter):
            raise RuntimeError(
                "captured sampler state but the live corpus cannot restore it"
            )
        setter(copy.deepcopy(state))

    def _capture_schedule(self) -> dict | None:
        if self._schedule is None:
            return None
        state_dict = getattr(self._schedule, "state_dict", None)
        if not callable(state_dict):
            return None
        try:
            return copy.deepcopy(state_dict())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("failed to capture the scheduler state") from exc

    def _restore_schedule(self, state: dict | None) -> None:
        if state is None or self._schedule is None:
            return
        loader = getattr(self._schedule, "load_state_dict", None)
        if not callable(loader):
            raise RuntimeError(
                "captured scheduler state but the live scheduler cannot restore it"
            )
        loader(copy.deepcopy(state))

    def _capture_training_modes(
        self, net: torch.nn.Module
    ) -> dict[str, bool]:
        return {
            name: bool(module.training)
            for name, module in net.named_modules()
        }

    def _restore_training_modes(
        self,
        net: torch.nn.Module,
        modes: dict[str, bool],
    ) -> None:
        modules = dict(net.named_modules())
        missing = sorted(set(modes).difference(modules))
        if missing:
            raise RuntimeError(
                "captured module training modes cannot be restored: "
                + ", ".join(missing)
            )
        for name, training in modes.items():
            modules[name].training = bool(training)

    def capture(
        self,
        net: torch.nn.Module,
        optim: torch.optim.Optimizer,
        scaler: Any | None = None,
    ) -> _GuardedSnapshot:
        """Snapshot the union of (state_store, cuda_rng, loop_rng, schedule)."""
        active_scaler = scaler if scaler is not None else self._scaler
        base = self._state_store.capture(net, optim, active_scaler)
        cuda_states, cuda_devices = self._capture_cuda_rng()
        loop_state = self._capture_loop_rng()
        schedule_state = self._capture_schedule()
        sampler_state = self._capture_sampler()
        step_offset = self._capture_step_offset()
        module_training_modes = self._capture_training_modes(net)
        return _GuardedSnapshot(
            base_snapshot=base,
            cuda_rng_states=cuda_states,
            cuda_rng_devices=cuda_devices,
            loop_rng_state=loop_state,
            schedule_state=schedule_state,
            sampler_state=sampler_state,
            step_offset=step_offset,
            module_training_modes=module_training_modes,
        )

    def restore(
        self,
        net: torch.nn.Module,
        optim: torch.optim.Optimizer,
        snap: _GuardedSnapshot,
        scaler: Any | None = None,
        *,
        optim_factory: Any,
    ) -> None:
        """Restore the union. Order matters: schedule first (it's a
        stateless dict), then loop RNG (sampler cursor), then the
        base snapshot (net + optim + scaler + CPU RNG), then CUDA RNG.
        Restoring the loop RNG last among the bookkeeping pieces
        means the next ``run_segment`` reads the EXACT same corpus
        cursor as before the probes.

        Device migration: the StateStoreImpl restore may rebuild the
        network shell on CPU (``record_rebuild`` instantiates a fresh
        ``MindNetwork`` whose params default to CPU). We migrate the
        rebuilt shell to the live device the captured net was on so
        the next probe sees ``cuda:0`` end-to-end (a CPU/CUDA
        mismatch inside the train loop's forward raises a device-side
        assert, observed when the first candidate's probe succeeded
        but the second one failed). The migration is idempotent --
        no-op when the rebuilt shell is already on the target device.
        """
        active_scaler = scaler if scaler is not None else self._scaler
        self._restore_schedule(snap.schedule_state)
        # Capture the live device BEFORE the StateStore restore
        # rebuilds the shell (so we know what device the captured
        # net was running on).
        try:
            target_device = next(net.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")
        self._state_store.restore(
            net, optim, snap.base_snapshot,
            active_scaler,
            optim_factory=optim_factory,
        )
        # Re-migrate the rebuilt shell to the captured device. The
        # shell was instantiated on CPU by ``record_rebuild``; the
        # state-dict load copies values into the new buffers but
        # does NOT change device.
        #
        # The previous implementation only checked the FIRST
        # parameter's device, which is the live net's ``embed.weight``
        # (cuda:0). After the rebuild, the BLOCK children are CPU-
        # resident while the embed / lm_head stay on cuda:0, so the
        # single-parameter probe falsely reports "already on
        # target_device" and the CPU-resident blocks leak into the
        # next probe, where ``rms_normalize`` raises a CUDA/CPU
        # device mismatch. Recurse over every parameter / buffer --
        # any tensor off the target device triggers the migration.
        migrated = False
        for tensor in list(net.parameters()) + list(net.buffers()):
            if (
                isinstance(tensor, torch.Tensor)
                and hasattr(tensor, "device")
                and tensor.device != target_device
            ):
                migrated = True
                break
        if migrated:
            net.to(target_device)
            # Optimizer state may also be on the old device (the
            # rebuilt optimiser is CPU-resident); migrate it too.
            if hasattr(optim, "state"):
                for entry in optim.state.values():
                    if isinstance(entry, dict):
                        for k, v in list(entry.items()):
                            if (
                                isinstance(v, torch.Tensor)
                                and hasattr(v, "device")
                                and v.device != target_device
                            ):
                                entry[k] = v.to(target_device)
        self._restore_sampler(snap.sampler_state)
        self._restore_loop_rng(snap.loop_rng_state)
        self._restore_step_offset(snap.step_offset)
        self._restore_training_modes(net, snap.module_training_modes)
        if snap.base_snapshot.rng_state is not None:
            torch.set_rng_state(snap.base_snapshot.rng_state)
        self._restore_cuda_rng(snap.cuda_rng_states, snap.cuda_rng_devices)


def state_hash(snap: _GuardedSnapshot) -> str:
    """Hash the UNION the guard captured -- net + optim + scaler + CPU RNG
    + CUDA RNG + loop RNG + schedule. Any piece not captured is not
    hashed (a missing piece would silently drop out of the byte-exact
    guarantee; the spec requires FAIL-LOUDLY, never silently skip).

    Hashing strategy: hash the VALUES of every captured piece, not
    the pickled OBJECT identity. The StateStoreImpl rebuild path
    (Path B) re-allocates parameter tensors -- the rebuilt shell's
    ``data_ptr()`` differs from the captured one even when the
    state-dict values are byte-equal. A pickled-object hash would
    catch the rebuild as a "change" (false positive) while a
    VALUES hash correctly reports byte-equal state. The byte-exact
    contract is on tensor VALUES + tensor RNG states + schedule
    dicts; the ``data_ptr`` is a runtime address that the
    architecture rebuild legitimately reallocates.
    """
    import hashlib

    h = hashlib.sha256()
    # Base snapshot values: walk net_state + optim_state + scaler_state
    # + rng_state + arch_record in DETERMINISTIC order and hash their
    # serialised forms.
    h.update(_hash_state_dict(snap.base_snapshot.net_state))
    h.update(_hash_optim_state(snap.base_snapshot.optim_state))
    if snap.base_snapshot.scaler_state is not None:
        h.update(_hash_state_dict(snap.base_snapshot.scaler_state))
    if snap.base_snapshot.rng_state is not None:
        if hasattr(snap.base_snapshot.rng_state, "cpu"):
            h.update(bytes(snap.base_snapshot.rng_state.cpu().numpy().tobytes()))
        else:
            h.update(repr(snap.base_snapshot.rng_state).encode())
    # Arch record: dataclass, hash its pickle (deterministic).
    if snap.base_snapshot.arch_record is not None:
        import dataclasses as _dc
        if _dc.is_dataclass(snap.base_snapshot.arch_record):
            # ``asdict`` recurses; the lego_specs dict may carry tensors
            # but here it's plain -- the architecture record only holds
            # axis strings + ints.
            from dataclasses import asdict
            d = asdict(snap.base_snapshot.arch_record)
            h.update(repr(sorted(d.items())).encode())
    if snap.cuda_rng_states is not None:
        for state in snap.cuda_rng_states:
            if hasattr(state, "cpu"):
                h.update(bytes(state.cpu().numpy().tobytes()))
            else:
                h.update(repr(state).encode())
    h.update(repr(sorted(snap.loop_rng_state.items())).encode())
    if snap.schedule_state is not None:
        h.update(repr(sorted(snap.schedule_state.items())).encode())
    if snap.sampler_state is not None:
        h.update(repr(sorted(snap.sampler_state.items())).encode())
    if snap.step_offset is not None:
        h.update(repr(int(snap.step_offset)).encode())
    if snap.module_training_modes:
        h.update(
            repr(sorted(snap.module_training_modes.items())).encode()
        )
    return h.hexdigest()


def _hash_state_dict(sd: dict) -> bytes:
    """Hash a state-dict's tensor VALUES in key-sorted order.

    A pickled-object hash would catch ``data_ptr`` changes from the
    StateStoreImpl rebuild path (Path B); a tensor-VALUES hash is
    the byte-exact surface the SPEC requires.
    """
    import hashlib
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        v = sd[k]
        if hasattr(v, "cpu"):
            h.update(bytes(v.cpu().numpy().tobytes()))
        else:
            h.update(repr(v).encode())
    return h.digest()


def _hash_optim_state(sd: dict) -> bytes:
    """Hash an optimizer state-dict's tensor VALUES, key-sorted.

    Skips ``_param_data_ptrs`` (runtime addresses that legitimately
    change across a StateStoreImpl rebuild) and ``_param_data_clones``
    (Path-C fallback only; absent in production). Hashes ``state`` +
    ``param_groups``.
    """
    import hashlib
    h = hashlib.sha256()
    # Walk the top-level keys (state, param_groups, possibly
    # _param_data_ptrs which we skip).
    for k in sorted(sd.keys()):
        if k.startswith("_param_data_"):
            # Runtime pointer / clone data: not part of the byte-
            # exact contract (the architecture rebuild reallocates
            # these legitimately).
            continue
        v = sd[k]
        h.update(k.encode())
        if isinstance(v, dict):
            h.update(_hash_optim_state_inner(v).digest())
        elif isinstance(v, list):
            for item in v:
                h.update(_hash_optim_state_inner({"_": item}).digest())
        else:
            h.update(repr(v).encode())
    return h.digest()


def _hash_optim_state_inner(d: dict) -> "hashlib._Hash":
    """Hash a nested dict whose values may be tensors / ints / dicts."""
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(d.items(), key=lambda x: str(x[0])):
        h.update(repr(k).encode())
        if isinstance(v, torch.Tensor):
            h.update(bytes(v.detach().cpu().numpy().tobytes()))
        elif isinstance(v, dict):
            h.update(_hash_optim_state_inner(v).digest())
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, torch.Tensor):
                    h.update(bytes(item.detach().cpu().numpy().tobytes()))
                else:
                    h.update(repr(item).encode())
        else:
            h.update(repr(v).encode())
    return h


__all__ = ["ProbeStateGuard", "state_hash"]
