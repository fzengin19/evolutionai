"""Depth-2 Part 1 -- grown-base builder (experiments-lane infrastructure).

A GROWN BASE is a base network with one (or more) committed Lego blocks docked
at the END of the stack (the live-commit "stack-on-top" position). The growth
controller docks a Lego by appending a ``MaskedBlock(IdentityBlock,
LegoBlockImpl)`` plus a companion ``MaskedCross`` to the network. The grown
base is a valid evaluation target by itself (function-preserving at the
``mask=0`` identity init) and is the upstream input for depth-2 data
collection (the factory probes a SECOND lego on top of the grown base).

The helper persists the grown model in the SAME on-disk format
(``AtomicCheckpointStore``) the data factory already reads for a base. The
``extra`` payload carries the ORIGINAL ``val_stream`` (so the anchor /
threshold path keeps working) plus a NEW ``committed_lego_specs`` key the
loader reads to re-dock identically and a ``base_ckpt_sha256`` provenance
field.

This file is INFRASTRUCTURE ONLY (Part 1): it does NOT touch the factory
loop, the engine, or production entrypoints. It imports ``evolutionai`` (the
experiment lane may) but it never edits it (the lane must NEVER edit it).

Constraints (DEPTH2_PART1_SPEC.md):
  * ``inject.make_controller(net, spec)`` + ``ctrl._append_lego(spec)`` is
    the REAL commit path. No ``apply_pathology``, no re-tighten to
    island-only, no ``_freeze_base_params`` -- this is a grown BASE, not a
    probe.
  * ``LegoSpec`` is the contract type for ``lego_specs`` (not
    ``GeneratedCandidate``). The caller passes ``candidate.spec`` in.
  * The ``AtomicCheckpointStore``'s arch validation rejects a grown net
    whose ``n_blocks`` does not match the live shell. The load path docks
    FIRST and THEN calls ``store.load`` so the live shell's
    ``architecture_record()`` matches the saved one.
  * ``island_steps > 0`` is OUT OF SCOPE for Part 1 -- the controller here
    has ``train_loop=None``. Calling it raises a clear, documented error;
    a follow-up Part-2 helper is the right home for the training leg.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import inject
from base_loader import load_base
from evolutionai.config.base_run import BaseRunSpec
from evolutionai.core.interfaces.lego import LegoSpec
from evolutionai.orchestration.wiring import build_base_network
from evolutionai.training.checkpoint import AtomicCheckpointStore

__all__ = ["build_grown_base", "build_grown_net", "save_grown_net", "load_grown_base"]


def _sha256_file(path: Path) -> str:
    """Hash a file by streaming 8 MiB chunks -- a 194 MiB checkpoint does not
    fit in a single ``read()`` without OS-level allocations."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lego_spec_to_dict(spec: LegoSpec) -> dict:
    """Serialize a ``LegoSpec`` to a JSON-friendly dict.

    Schema is EXPLICIT (not the dataclass ``asdict`` implicit layout) so a
    future ``LegoSpec`` field addition that should NOT round-trip through
    the grown-base payload fails loudly here rather than silently
    drifting. The fields listed are the ones ``_append_lego`` needs to
    reproduce the docked block identically (name + layers + hyper_ports +
    gate type + exit-gate toggles + axis extras)."""
    return {
        "name": str(spec.name),
        "layers": [dict(layer) for layer in spec.layers],
        "hyper_ports": [int(p) for p in spec.hyper_ports],
        "gate_type": str(spec.gate_type),
        "exit_gate": bool(spec.exit_gate),
        "exit_gate_max_iters": int(spec.exit_gate_max_iters),
        "extras": dict(spec.extras),
    }


def _dict_to_lego_spec(payload: dict) -> LegoSpec:
    """Inverse of ``_lego_spec_to_dict``; reconstruct a ``LegoSpec``.

    The contract is purely value-object: a round-tripped spec is byte-equal
    to the original ``LegoSpec`` modulo dataclass equality (frozen, so
    ``__eq__`` is field-wise). The caller passes this back to
    ``_append_lego`` to reproduce the same docked block."""
    if not isinstance(payload, dict):
        raise TypeError(
            f"committed_lego_specs entry must be a dict; got {type(payload).__name__}"
        )
    return LegoSpec(
        name=str(payload.get("name", "")),
        layers=tuple(dict(layer) for layer in payload.get("layers", ())),
        hyper_ports=tuple(int(p) for p in payload.get("hyper_ports", ())),
        gate_type=str(payload.get("gate_type", "plastic")),
        exit_gate=bool(payload.get("exit_gate", False)),
        exit_gate_max_iters=int(payload.get("exit_gate_max_iters", 2)),
        extras=dict(payload.get("extras", {})),
    )


def _extra_for_grown(base_extra: dict, lego_specs: Sequence[LegoSpec],
                      base_ckpt_sha: str) -> dict:
    """Build the on-disk ``extra`` payload for a grown checkpoint.

    Preserves the base's ``val_stream`` verbatim so the anchor / threshold
    path keeps working unchanged; adds ``committed_lego_specs`` and
    ``base_ckpt_sha256``; carries forward the other base fields (sampler
    state, RNG, batch plan) so a future resume path sees a consistent
    payload."""
    payload = dict(base_extra)
    payload["val_stream"] = dict(base_extra["val_stream"])
    payload["committed_lego_specs"] = [_lego_spec_to_dict(s) for s in lego_specs]
    payload["base_ckpt_sha256"] = str(base_ckpt_sha)
    payload["grown_blocks_count"] = len(lego_specs)
    return payload


def _validate_lego_specs(lego_specs: Sequence[LegoSpec]) -> tuple[LegoSpec, ...]:
    """Type-check + length-check the caller-supplied ``lego_specs``."""
    if not isinstance(lego_specs, Sequence) or isinstance(lego_specs, str):
        raise TypeError(
            f"lego_specs must be a sequence of LegoSpec; got {type(lego_specs).__name__}"
        )
    lego_specs = tuple(lego_specs)
    if not lego_specs:
        raise ValueError("lego_specs is empty; nothing to dock")
    if not all(isinstance(s, LegoSpec) for s in lego_specs):
        raise TypeError(
            "every entry of lego_specs must be a LegoSpec"
        )
    return lego_specs


def build_grown_net(
    base_ckpt: Path | str,
    lego_specs: Sequence[LegoSpec],
    spec: BaseRunSpec,
    *,
    device: str = "cpu",
) -> tuple:
    """Build a grown net in memory: load ``base_ckpt``, dock each
    ``LegoSpec`` via the live commit path, and return ``(net, base_extra)``.

    Shared building block used by BOTH ``build_grown_base`` (which then
    persists) and the round-trip test (which needs the in-memory builder's
    net to compare against the reloaded net).
    """
    lego_specs = _validate_lego_specs(lego_specs)

    net, base_extra = load_base(Path(base_ckpt), spec, device=str(device))
    if "val_stream" not in base_extra or base_extra["val_stream"] is None:
        raise ValueError(
            f"base checkpoint '{base_ckpt}' has no 'val_stream' in extra; "
            "cannot grow a base whose anchor/threshold path would break."
        )
    base_n_blocks = len(net.blocks)

    # ``inject.make_controller`` constructs a real ``GrowthControllerImpl``
    # whose ``_append_lego`` is the live commit path (hyper_ports /
    # learnable gate / companion MaskedCross produced exactly as the
    # production dock does). We dock every LegoSpec IN ORDER; no
    # ``apply_pathology``, no re-tighten to island-only, no
    # ``_freeze_base_params`` -- this is a grown BASE, not a probe.
    ctrl = inject.make_controller(net, spec, seed=int(spec.torch_seed))
    for lego in lego_specs:
        ctrl._append_lego(lego)              # noqa: SLF001 -- live commit path

    if len(net.blocks) != base_n_blocks + len(lego_specs):
        raise RuntimeError(
            f"build_grown_net: expected {base_n_blocks + len(lego_specs)} "
            f"blocks after docking, got {len(net.blocks)}; the controller's "
            "_append_lego did not append one block per LegoSpec."
        )

    # Verify the grown net's architecture_record() is well-formed before
    # returning -- the spec mandates a sanity check BEFORE persist. The store
    # reads the arch from the live net; an ill-formed record here would
    # silently produce a self-contradictory on-disk payload.
    rec = net.architecture_record()
    if int(rec.n_blocks) != len(net.blocks):
        raise RuntimeError(
            f"build_grown_net: architecture_record n_blocks={rec.n_blocks} "
            f"!= live len(blocks)={len(net.blocks)}; refusing to return a "
            "self-contradictory grown net."
        )

    return net, base_extra


def build_grown_base(
    base_ckpt: Path | str,
    lego_specs: Sequence[LegoSpec],
    spec: BaseRunSpec,
    out_ckpt: Path | str,
    *,
    device: str = "cpu",
    island_steps: int = 0,
) -> Path:
    """Load ``base_ckpt`` into a fresh shell, dock each ``LegoSpec`` via the
    REAL commit path (``inject.make_controller`` + ``_append_lego``), and
    persist the GROWN model to ``out_ckpt`` in the SAME ``AtomicCheckpointStore``
    format the data factory reads for a base.

    The returned path is the same as ``out_ckpt`` (resolved to absolute).

    ``extra`` payload contract:
      * ``val_stream`` -- copied verbatim from the base's ``extra`` so the
        anchor / threshold path keeps working.
      * ``committed_lego_specs`` -- a list of dicts, one per docked Lego.
        Each dict carries every field ``_append_lego`` needs to reproduce
        the docked block identically (see ``_lego_spec_to_dict``).
      * ``base_ckpt_sha256`` -- SHA-256 of the source base checkpoint for
        provenance / dedupe.
      * ``grown_blocks_count`` -- integer count of legos docked (== len of
        ``committed_lego_specs``).

    ``island_steps > 0`` is OUT OF SCOPE for Part 1: the controller here
    has ``train_loop=None`` and there is no wired training symbol. A
    follow-up helper will reuse the probe's TrainLoop path. Raising
    ``NotImplementedError`` keeps the contract honest for Part 2.
    """
    if int(island_steps) != 0:
        # Part 1 has no wired training path; refuse loudly rather than
        # silently keep the identity-init lego.
        raise NotImplementedError(
            f"build_grown_base: island_steps={int(island_steps)} is not "
            "implemented in Part 1 -- the controller here has "
            "train_loop=None. The training leg belongs to a Part-2 "
            "helper that reuses the probe TrainLoop. Use "
            "island_steps=0 (identity-init grown base) for now."
        )

    lego_specs = _validate_lego_specs(lego_specs)
    net, base_extra = build_grown_net(base_ckpt, lego_specs, spec, device=str(device))
    return save_grown_net(
        net=net,
        base_extra=base_extra,
        lego_specs=lego_specs,
        base_ckpt=base_ckpt,
        out_ckpt=out_ckpt,
    )


def save_grown_net(
    *,
    net,
    base_extra: dict,
    lego_specs: Sequence[LegoSpec],
    base_ckpt: Path | str,
    out_ckpt: Path | str,
) -> Path:
    """Persist a pre-built grown net with the grown-base ``extra`` schema.

    Splits the persist step out of ``build_grown_base`` so a caller that
    already has a grown net in memory (e.g. the round-trip test comparing
    a builder's net to a loaded one) can write the SAME extra payload
    without re-docking (and re-randomising) the lego. ``build_grown_base``
    delegates here so the on-disk schema has exactly one source of truth.
    """
    lego_specs = _validate_lego_specs(lego_specs)
    base_sha = _sha256_file(Path(base_ckpt))
    extra = _extra_for_grown(base_extra, lego_specs, base_sha)

    store = AtomicCheckpointStore()
    out = store.save(
        path=Path(out_ckpt),
        net=net,
        optim=None,
        scaler=None,
        step=int(base_extra.get("step", 0)),
        extra=extra,
    )
    return out


def _peek_extra(path: Path) -> dict:
    """Read a checkpoint's ``extra`` without instantiating the network.

    Required by ``load_grown_base`` so we can discover the
    ``committed_lego_specs`` list and re-dock the legos on the fresh shell
    BEFORE handing it to ``AtomicCheckpointStore.load`` (whose arch
    validation refuses a 7-block live shell against an 8-block saved
    record). ``weights_only=True`` blocks arbitrary code execution via
    attacker-controlled pickles; the only fields we need are dict / list /
    primitive."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    extra = payload.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError(
            f"checkpoint '{path}' extra payload is not a dict; got "
            f"{type(extra).__name__}"
        )
    return extra


def load_grown_base(
    grown_ckpt: Path | str,
    spec: BaseRunSpec,
    *,
    device: str = "cpu",
) -> tuple:
    """Read a checkpoint written by ``build_grown_base`` and return
    ``(grown_net, extra)``.

    The grown net is a fresh ``build_base_network(spec)`` shell with each
    LegoSpec from ``committed_lego_specs`` re-docked via the SAME
    ``inject.make_controller`` + ``_append_lego`` path (and SAME ORDER) as
    the builder, then the saved weights are loaded with ``strict=True``.
    ``extra`` carries the original ``val_stream`` plus ``committed_lego_specs``
    so callers can chain a second lego dock without re-reading the file.

    ``len(grown_net.blocks) == spec.n_layers + len(extra['committed_lego_specs'])``
    by construction; the arch-mismatch path of ``AtomicCheckpointStore.load``
    would hard-fail if the rebuilt shell did not match the saved record.
    """
    extra = _peek_extra(Path(grown_ckpt))
    committed = extra.get("committed_lego_specs")
    if not isinstance(committed, list) or not committed:
        raise ValueError(
            f"checkpoint '{grown_ckpt}' has no 'committed_lego_specs' "
            "list; cannot reconstruct the grown architecture."
        )
    if "val_stream" not in extra or extra["val_stream"] is None:
        raise ValueError(
            f"checkpoint '{grown_ckpt}' has no 'val_stream' in extra; "
            "anchor/threshold path would break downstream."
        )
    lego_specs = tuple(_dict_to_lego_spec(entry) for entry in committed)

    # Fresh base shell (base ``spec.n_layers`` blocks), then dock each
    # ``LegoSpec`` via the live commit path so the resulting layout's
    # state-dict keys match the saved weights byte-for-byte.
    net = build_base_network(spec)
    base_n_blocks = len(net.blocks)
    ctrl = inject.make_controller(net, spec, seed=int(spec.torch_seed))
    for lego in lego_specs:
        ctrl._append_lego(lego)              # noqa: SLF001 -- live commit path
    if len(net.blocks) != base_n_blocks + len(lego_specs):
        raise RuntimeError(
            f"load_grown_base: re-dock produced {len(net.blocks)} blocks "
            f"(expected {base_n_blocks + len(lego_specs)}); the rebuilt "
            "shell would not match the saved state_dict."
        )

    # Now ``net.architecture_record()`` describes an L+1-block net; the
    # store's arch validation against the saved record accepts the match.
    store = AtomicCheckpointStore()
    restored = store.load(path=Path(grown_ckpt), net=net, optim=None, scaler=None)

    out_extra = dict(restored.get("extra", {}))
    out_extra.setdefault("step", restored.get("step"))
    net = net.to(device).eval()
    return net, out_extra


__all__ += ["_lego_spec_to_dict", "_dict_to_lego_spec"]
