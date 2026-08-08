"""Depth-2 Part 2 -- grown-base resolver (experiments-lane infrastructure).

A small experiment-lane resolver that gives the data factory
(``autonomous_data_loop.run``) and the threshold calibrator
(``calibrate_scaled_thresholds.main``) a single entry point for choosing
between the BARE base path (today's behavior) and a GROWN base path
(depth-2 collection: probe a SECOND lego on top of a committed lego).

The bare path is BYTE-IDENTICAL to today:
    * the resolver returns the same ``(ckpt, sha256)`` as a direct
      ``_sha256(base_ckpt)``;
    * the returned ``net_loader()`` is a thin wrapper around
      ``base_loader.load_base`` (no extra dispatch, no new exception
      sites, no new state);
    * the factory's downstream code (manifest, row provenance, anchor
      plan, threshold provenance) sees the SAME ``ckpt`` and ``sha`` it
      saw before this change.

The grown path is the NEW opt-in code path:
    * the resolver returns the GROWN ckpt path + the GROWN sha256 so
      calibration, anchor cache, and row provenance are all keyed to
      the grown checkpoint (a grown base is a different base -> its own
      calibration artifact, never the bare base's -- per DEPTH2_PART2_SPEC
      item 5);
    * the returned ``net_loader()`` is a thin wrapper around
      ``grown_base_builder.load_grown_base`` (Part 1's loader handles
      the committed-lego re-dock + the same arch-strict checkpoint
      load).

This file is INFRASTRUCTURE ONLY. It does NOT touch the factory loop,
the engine, or production entrypoints. It imports ``evolutionai`` (the
experiment lane may) but it never edits it (the lane must NEVER edit
it).

Constraints (DEPTH2_PART2_SPEC.md):
  * ``base_loader.load_base`` is used UNCHANGED for the bare path.
  * ``grown_base_builder.load_grown_base(grown_ckpt, spec)`` is used for
    the grown path -- DO NOT reimplement the loading.
  * The grown path's sha is the GROWN ckpt's sha (NOT the bare base's).
  * ASCII only, no banned tokens, CPU-safe.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from base_loader import load_base
from evolutionai.config.base_run import BaseRunSpec
from grown_base_builder import load_grown_base

SOURCE_BARE = "bare"
SOURCE_GROWN = "grown"

NetLoader = Callable[[], tuple]


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a checkpoint file (1 MiB chunks).

    Identical chunk size and algorithm to ``phase1_gonogo._sha256`` so
    the resolver's sha is bit-for-bit equal to the sha the factory
    computes for the SAME file today (the bare-path regression test
    asserts this directly)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def derive_probe_spec(spec: BaseRunSpec, net, extra: dict) -> BaseRunSpec:
    """Return the base-run spec with the grown depth visible to the probe.

    ``load_grown_base`` rebuilds the committed Lego stack on top of the base
    shell.  The probe still uses the same dimensions, seed, optimizer, and
    corpus settings, but its effective dock index is the loaded block count.
    Keep this derived object probe-only: rebuilding a network from it is not a
    loading operation and would discard the committed Lego modules.
    """
    committed = extra.get("committed_lego_specs")
    if not isinstance(committed, list) or not committed:
        raise ValueError(
            "derive_probe_spec: grown extra must contain a non-empty "
            "committed_lego_specs list"
        )
    actual_blocks = len(getattr(net, "blocks", ()))
    expected_blocks = int(spec.n_layers) + len(committed)
    if actual_blocks != expected_blocks:
        raise ValueError(
            "derive_probe_spec: loaded grown depth does not match its "
            f"base spec and committed Lego count ({actual_blocks} != "
            f"{expected_blocks})"
        )
    if actual_blocks == int(spec.n_layers):
        return spec
    # ``base_blocks=None`` asks BaseRunSpec to derive a probe-only block list
    # for the effective depth.  The actual grown network remains the object
    # returned by load_grown_base; this spec only carries the dock index.
    return replace(spec, n_layers=actual_blocks, base_blocks=None)


def resolve_probe_base(
    spec: BaseRunSpec,
    *,
    base_ckpt: Path | str | None = None,
    grown_base_ckpt: Path | str | None = None,
    device: str = "cpu",
) -> tuple[NetLoader, Path, str, str]:
    """Resolve the (net_loader, ckpt_path, sha256, source_label) tuple the
    factory / calibrator use to drive a probe over either the BARE base or a
    GROWN base.

    Arguments:
        spec: The base's ``BaseRunSpec``. The grown path threads the SAME
            base spec through ``load_grown_base`` (Part 1's loader re-docks
            ``committed_lego_specs`` onto a fresh ``build_base_network(spec)``
            shell -- the base spec is the right key).
        base_ckpt: Path to a bare-base checkpoint (a periodic
            ``ckpt_step_<NNNNN>.pt`` or a closing ``ckpt.pt``). REQUIRED
            when ``grown_base_ckpt`` is None; passing both paths is rejected.
        grown_base_ckpt: Path to a grown-base checkpoint written by
            ``grown_base_builder.build_grown_base``. When given, the
            resolver returns the GROWN path (sha + loader + provenance).
        device: Torch device the returned ``net_loader`` materialises nets
            on (default ``cpu``).

    Returns:
        A 4-tuple ``(net_loader, ckpt_path, sha256, source_label)``:
          * ``net_loader``: a zero-arg callable that returns
            ``(net, extra)`` for a FRESH shell. Fresh-per-call so the
            factory's per-candidate independence contract (each probe
            starts from an untouched base / grown net) holds. For the
            bare path it wraps ``base_loader.load_base``; for the
            grown path it wraps ``grown_base_builder.load_grown_base``.
          * ``ckpt_path``: ``Path`` to the actual checkpoint used. For
            the bare path this is ``base_ckpt``; for the grown path it
            is ``grown_base_ckpt``. Thread this into the row's
            ``base_checkpoint`` / ``base_ckpt_sha256`` provenance.
          * ``sha256``: sha256 of ``ckpt_path``. Thread this into
            ``base_ckpt_sha256`` and the threshold / anchor cache
            provenance.
          * ``source_label``: ``"bare"`` or ``"grown"`` -- informational,
            for the manifest / audit lane.

    Exactly one of ``base_ckpt`` / ``grown_base_ckpt`` must be non-None:
      * ``grown_base_ckpt`` given -> GROWN path.
      * both None -> ``ValueError`` (no base to resolve).
    """
    if grown_base_ckpt is not None and base_ckpt is not None:
        # Explicit refusal: an operator who passes both has a confusion
        # bug; silently picking one would mask it.
        raise ValueError(
            "resolve_probe_base: pass EITHER base_ckpt (bare) OR "
            "grown_base_ckpt -- not both. The grown path is a deliberate "
            "depth-2 opt-in; the bare path is the bare-base default."
        )
    if grown_base_ckpt is None and base_ckpt is None:
        raise ValueError(
            "resolve_probe_base: one of base_ckpt / grown_base_ckpt is required"
        )

    if grown_base_ckpt is not None:
        ckpt = Path(grown_base_ckpt)
        sha = _sha256(ckpt)

        def _load_grown() -> tuple:
            return load_grown_base(ckpt, spec, device=str(device))

        return _load_grown, ckpt, sha, SOURCE_GROWN

    # Bare path: BYTE-IDENTICAL to today's flow. ``load_base`` returns
    # ``(net, extra)`` exactly as the factory / calibrator / anchor ctx
    # already call it; the resolver adds no exception site.
    ckpt = Path(base_ckpt)  # type: ignore[arg-type]
    sha = _sha256(ckpt)

    def _load_bare() -> tuple:
        return load_base(ckpt, spec, device=str(device))

    return _load_bare, ckpt, sha, SOURCE_BARE


__all__ = [
    "derive_probe_spec",
    "resolve_probe_base",
    "SOURCE_BARE",
    "SOURCE_GROWN",
]
