"""Acceptance for ``grown_base_builder`` (DEPTH2_PART1_SPEC.md).

CPU-only, scale_1, GPU-free. Anchors the repo root the same way sibling
accept scripts do (a ``REPO`` ``Path(...).resolve().parents[4]`` constant, NOT
a bare relative ``runs/...``). Skips cleanly (prints ``SKIP`` and exits 0)
when the base checkpoint is absent, so a machine without the artifact never
fails the run.

The original SPEC acceptance covered only the happy path: a single
``build_grown_net + save_grown_net`` flow whose only assertions were block
count, ``val_stream`` payload equality, and a state-dict round-trip against
the in-memory builder. The test auditor identified seven surviving
mutations: a no-op ``build_grown_base``, a missing ``base_ckpt_sha256``,
wrong serialised lego fields, perturbed island weights, a wrong
docking/cross path, ``strict=False`` on the loader, and single-lego-only
coverage. The phases below close every one of them.

Phase map:
  * (1)/(1b)   in-memory build + save  (unchanged from original)
  * (2)/(3)    loader returns the right block count + val_stream equality
  * (4)        in-memory state-dict round-trip  (unchanged from original)
  * (5)        forward finite logits of the right shape  (unchanged)
  * (6)        PUBLIC ``build_grown_base`` direct call writes a valid file
               AND the file's on-disk ``net_state`` equals the loaded net
               (proves the published entry point actually persists, and
               that ``store.load`` is strict)
  * (7)        ``extra['committed_lego_specs']`` is byte-equal to
               ``[_lego_spec_to_dict(lego)]``  (catches wrong lego
               name / extras / gate / ports / order)
  * (8)        ``extra['base_ckpt_sha256']`` is byte-equal to an
               independently-computed ``hashlib.sha256(base_ckpt)``
  * (9)        identity preservation: grown net logits at ``mask=0`` are
               ``allclose`` to the BASE's logits on the same CPU token
               batch  (catches perturbed island weights, nonzero gate,
               and wrong docking/cross)
  * (10)       topology / gate / cross sanity: the newest block is
               ``MaskedBlock(IdentityBlock, LegoBlockImpl)`` with a
               learnable gate at ~1e-4, plus a new ``MaskedCross`` appended
  * (11)       multi-lego: TWO distinct ``LegoSpec``s, block count
               == base + 2, persisted order == input order, loaded
               state-dict allclose to the file
  * (12)       strict-load rejection: a state-dict with one key dropped
               is REJECTED by ``load_grown_base`` (catches ``strict=False``)
  * (13)       missing ``val_stream`` in the checkpoint's extra is
               REJECTED by ``load_grown_base`` with a clear error
  * (14)       malformed metadata: empty ``committed_lego_specs`` and a
               non-dict entry are both REJECTED
  * (15)       ``island_steps > 0`` raises the documented
               ``NotImplementedError`` (Part 1 has no wired training path)
  * (16)       empty ``lego_specs`` and a non-``LegoSpec`` element are
               both REJECTED at the builder's input boundary

Prints ``ACCEPT: grown_base GREEN`` on success; nonzero exit on any failure.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random_legos as R  # noqa: E402
import torch  # noqa: E402
from grown_base_builder import (  # noqa: E402
    _lego_spec_to_dict,
    build_grown_base,
    build_grown_net,
    load_grown_base,
    save_grown_net,
)
from train_scaled_base import scaled_spec  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
BASE_CKPT = REPO / "runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt"
# The SSD / mamba-family attentions (mamba, mamba2, mamba3, gdn) compile to
# Triton kernels that are CUDA-only. The test target is "CPU-only";
# filter the generator pool to attention kinds whose forward works on CPU
# so the test never silently picks a Triton-only lego.
CPU_OK_ATTN = frozenset({"softmax", "differential", "relu2", "sigmoid", "sparse"})


def _val_stream_eq(left, right) -> bool:
    """Strict payload equality (no tensor allclose). The val_stream dict is
    JSON-serialisable (no tensors), so a ``json.dumps`` round-trip is the
    strongest possible comparison."""
    try:
        return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)
    except (TypeError, ValueError):
        return False


def _round_trip_state_dict_eq(left_state, right_state) -> tuple[bool, str]:
    """Compare two state-dicts: KEYS must match exactly; floating-point
    tensors must be allclose; integer / bool tensors must be equal."""
    if set(left_state.keys()) != set(right_state.keys()):
        return False, (
            f"state-dict key mismatch: only-left="
            f"{set(left_state) - set(right_state)} only-right="
            f"{set(right_state) - set(left_state)}"
        )
    for key in left_state:
        a = left_state[key]
        b = right_state[key]
        if a.dtype.is_floating_point:
            if not torch.allclose(a, b):
                return False, f"floating-point mismatch at {key}"
        else:
            if not torch.equal(a, b):
                return False, f"integer / bool mismatch at {key}"
    return True, ""


def _sha256_file(path: Path) -> str:
    """Streamed SHA-256 (8 MiB chunks) of a file. Independent reference
    implementation to assert ``extra['base_ckpt_sha256']`` is what the
    builder's own hash returns for the SAME file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pick_cpu_ok_lego(*, max_pick: int = 1) -> list:
    """Deterministic pick from the generator. Returns up to ``max_pick``
    distinct CPU-friendly ``GeneratedCandidate``s (no two share an
    ``architecture_hash``)."""
    cfg = R.GeneratorConfig(
        target_candidates=200, max_attempts=800, seed=11, n_base_blocks=7,
    )
    out = R.generate(cfg)
    seen_arch: set[str] = set()
    picked: list = []
    for c in out["accepted"]:
        attns = c.metadata["attention_sequence"]
        if not all(a in CPU_OK_ATTN for a in attns):
            continue
        if c.architecture_hash in seen_arch:
            continue
        seen_arch.add(c.architecture_hash)
        picked.append(c)
        if len(picked) >= max_pick:
            break
    return picked


def _pick_same_axis_diff_ports() -> tuple:
    """Pick two CPU-friendly candidates with the SAME attention-axis
    sequence and depth, but DIFFERENT ``hyper_ports``. This isolates the
    hyper-port wiring from the attention-axis wiring so a "reversed
    order / wrong port / wrong axis" mutation of the multi-lego path is
    caught at the live-module level (phase 19)."""
    cfg = R.GeneratorConfig(
        target_candidates=400, max_attempts=1600, seed=11, n_base_blocks=7,
    )
    out = R.generate(cfg)
    cpu_legos = [
        c for c in out["accepted"]
        if all(a in CPU_OK_ATTN for a in c.metadata["attention_sequence"])
    ]
    for i, a in enumerate(cpu_legos):
        for j, b in enumerate(cpu_legos):
            if i >= j:
                continue
            same_depth = len(a.spec.layers) == len(b.spec.layers)
            same_axis = (
                [lyr["attention"] for lyr in a.spec.layers]
                == [lyr["attention"] for lyr in b.spec.layers]
            )
            if same_depth and same_axis and a.spec.hyper_ports != b.spec.hyper_ports:
                return a, b
    return None, None


def _lego_spec_to_dict_independent(spec) -> dict:
    """Reference serializer independent of ``grown_base_builder._lego_spec_to_dict``.

    Built from the ``LegoSpec`` dataclass fields directly (via stdlib
    ``dataclasses.asdict``) so a broken serializer in the implementation
    cannot make this reference agree with itself. Tuples are normalised
    to lists to match the on-disk JSON-friendly payload; the inner
    ``layers`` items become plain dicts (already plain dicts after
    ``asdict``'s deep recursion)."""
    raw = dataclasses.asdict(spec)
    return {
        "name": str(raw["name"]),
        "layers": [dict(layer) for layer in raw["layers"]],
        "hyper_ports": [int(p) for p in raw["hyper_ports"]],
        "gate_type": str(raw["gate_type"]),
        "exit_gate": bool(raw["exit_gate"]),
        "exit_gate_max_iters": int(raw["exit_gate_max_iters"]),
        "extras": dict(raw["extras"]),
    }


def _lego_state_dict_keys(net) -> list[str]:
    """Return the state-dict keys belonging to the newest block's
    ``LegoBlockImpl`` (everything under ``blocks.<n-1>.new.``) PLUS the
    mask parameter key (``blocks.<n-1>.mask``) if present. Used by the
    deliberate-perturbation phase (20) to mutate only the island."""
    n = len(net.blocks)
    prefix = f"blocks.{n - 1}.new."
    mask_key = f"blocks.{n - 1}.mask"
    state = net.state_dict()
    keys = [k for k in state if k.startswith(prefix)]
    if mask_key in state:
        keys.append(mask_key)
    return keys


def _save_perturbed_island(src_ckpt: Path, net, dest_ckpt: Path,
                           *, scale: float = 2.0, mask_scale: float = 5.0) -> int:
    """Take ``src_ckpt``, perturb EVERY island weight by ``randn * scale``
    and the mask by ``mask_scale``, write the result to ``dest_ckpt`` via
    a direct ``torch.save`` (NOT the store, which would re-validate).
    Returns the number of perturbed keys."""
    payload = torch.load(src_ckpt, weights_only=False, map_location="cpu")
    state = dict(payload["net_state"])
    full = net.state_dict()
    perturbed = 0
    for k in _lego_state_dict_keys(net):
        if k not in state or k not in full:
            continue
        if state[k].dtype.is_floating_point:
            if k.endswith(".mask"):
                state[k] = state[k] * float(mask_scale)
            else:
                state[k] = state[k] + torch.randn_like(full[k]) * float(scale)
            perturbed += 1
    payload["net_state"] = state
    torch.save(payload, dest_ckpt)
    return perturbed


def _save_ckpt_with_dropped_val_stream(src_ckpt: Path, dest_ckpt: Path) -> None:
    """Copy ``src_ckpt`` to ``dest_ckpt`` with the ``val_stream`` key
    REMOVED from ``extra``. Used by phase (21) to construct a base
    checkpoint that LOOKS loadable to ``AtomicCheckpointStore`` but
    MUST be refused by the grown-base builder."""
    payload = torch.load(src_ckpt, weights_only=False, map_location="cpu")
    extra = dict(payload["extra"])
    extra.pop("val_stream", None)
    payload["extra"] = extra
    torch.save(payload, dest_ckpt)


def _save_ckpt_with_mutated_extra(src_ckpt: Path, mutator, dest_ckpt: Path) -> None:
    """Read a valid grown checkpoint, let ``mutator(extra_dict)`` mutate the
    ``extra`` payload, and re-save via ``torch.save`` (NOT the store, which
    would re-validate). ``mutator`` must mutate in place. Used by the
    malformed-metadata and missing-val_stream tests to construct a payload
    that LOOKS like a grown checkpoint to ``_peek_extra`` but breaks the
    load contract downstream."""
    saved = torch.load(src_ckpt, weights_only=True, map_location="cpu")
    extra = dict(saved["extra"])
    mutator(extra)
    saved["extra"] = extra
    torch.save(saved, dest_ckpt)


def main() -> int:
    if not BASE_CKPT.is_file():
        print(f"SKIP: base checkpoint not found at {BASE_CKPT}")
        return 0

    profile, spec = scaled_spec(1)
    base_n_layers = int(spec.n_layers)
    expected_total = base_n_layers + 1   # dock ONE lego

    picked = _pick_cpu_ok_lego(max_pick=2)
    if len(picked) < 2:
        print(
            f"FAIL: random_legos.generate produced {len(picked)} CPU-friendly "
            "distinct candidates (need >= 2 for multi-lego phase)",
            file=sys.stderr,
        )
        return 1
    candidate, arch_hash = picked[0], picked[0].architecture_hash
    lego_spec = candidate.spec
    lego_b = picked[1]
    lego_b_spec = lego_b.spec

    # A second pair: SAME attention axis, same depth, DIFFERENT hyper_ports.
    # Used by phase (19) to assert the multi-lego path docks the live modules
    # in input order with the right per-lego hyper_ports (a wrong order / wrong
    # port survives a metadata-only check).
    sa, sb = _pick_same_axis_diff_ports()
    if sa is None or sb is None:
        print(
            "FAIL: random_legos.generate produced no same-axis / diff-ports pair",
            file=sys.stderr,
        )
        return 1
    sa_spec = sa.spec
    sb_spec = sb.spec

    print(
        f"# lego A: {candidate.candidate_id} arch_hash={arch_hash} "
        f"attn={candidate.metadata['attention_sequence']} ports={lego_spec.hyper_ports}"
    )
    print(
        f"# lego B: {lego_b.candidate_id} arch_hash={lego_b.architecture_hash} "
        f"attn={lego_b.metadata['attention_sequence']} ports={lego_b_spec.hyper_ports}"
    )
    print(
        f"# lego SA (same-axis A): {sa.candidate_id} attn="
        f"{sa.metadata['attention_sequence']} ports={sa_spec.hyper_ports}"
    )
    print(
        f"# lego SB (same-axis B): {sb.candidate_id} attn="
        f"{sb.metadata['attention_sequence']} ports={sb_spec.hyper_ports}"
    )

    tmp_dir = Path(tempfile.mkdtemp())
    out_ckpt = tmp_dir / "grown_base.pt"
    try:
        return _run_phases(
            tmp_dir=tmp_dir,
            out_ckpt=out_ckpt,
            spec=spec,
            base_n_layers=base_n_layers,
            expected_total=expected_total,
            candidate=candidate,
            lego_spec=lego_spec,
            lego_b=lego_b,
            lego_b_spec=lego_b_spec,
            sa=sa,
            sa_spec=sa_spec,
            sb=sb,
            sb_spec=sb_spec,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_phases(
    *,
    tmp_dir: Path,
    out_ckpt: Path,
    spec,
    base_n_layers: int,
    expected_total: int,
    candidate,
    lego_spec,
    lego_b,
    lego_b_spec,
    sa,
    sa_spec,
    sb,
    sb_spec,
) -> int:
    """Run every phase in order. Returns 0 on full success, 1 on first
    failure (with a FAIL line on stderr)."""

    def fail(label: str, msg: str) -> int:
        print(f"FAIL ({label}) {msg}", file=sys.stderr)
        return 1

    # (0) (1) (1b) in-memory build + save via the lower-level helpers
    # (kept for the in-memory round-trip in (4); the public entry point
    # is exercised in (6)).
    try:
        builder_net, base_extra = build_grown_net(
            BASE_CKPT, [lego_spec], spec, device="cpu",
        )
    except Exception as exc:
        return fail("1", f"build_grown_net raised: {type(exc).__name__}: {exc}")
    if len(builder_net.blocks) != expected_total:
        return fail(
            "1b",
            f"builder net n_blocks={len(builder_net.blocks)} (expected {expected_total})",
        )
    try:
        saved = save_grown_net(
            net=builder_net,
            base_extra=base_extra,
            lego_specs=[lego_spec],
            base_ckpt=BASE_CKPT,
            out_ckpt=out_ckpt,
        )
    except Exception as exc:
        return fail("1b", f"save_grown_net raised: {type(exc).__name__}: {exc}")
    if Path(saved) != out_ckpt or not out_ckpt.is_file():
        return fail("1b", f"saved path mismatch: {saved} vs {out_ckpt}")
    print("(1) grown-base checkpoint written                : PASS")
    print(f"(1b) builder net n_blocks == base_n + 1 == {expected_total} : PASS")

    # (2)(3) loader returns n_blocks + val_stream + committed spec count
    try:
        grown_net, grown_extra = load_grown_base(out_ckpt, spec, device="cpu")
    except Exception as exc:
        return fail("2", f"load_grown_base raised: {type(exc).__name__}: {exc}")
    if len(grown_net.blocks) != expected_total:
        return fail(
            "2",
            f"loaded n_blocks={len(grown_net.blocks)} (expected {expected_total})",
        )
    if "val_stream" not in grown_extra or grown_extra["val_stream"] is None:
        return fail("2", "loaded extra has no 'val_stream'")
    committed = grown_extra.get("committed_lego_specs")
    if not isinstance(committed, list) or len(committed) != 1:
        return fail("2", f"loaded 'committed_lego_specs' count={committed}")
    print(f"(2) load_grown_base n_blocks=={expected_total} + extra present : PASS")

    if not _val_stream_eq(grown_extra["val_stream"], base_extra["val_stream"]):
        return fail("3", "val_stream payloads NOT equal (json round-trip mismatch)")
    print("(3) val_stream EQUAL to base (serialised payload) : PASS")

    # (4) in-memory state-dict round-trip
    builder_sd = builder_net.state_dict()
    grown_sd = grown_net.state_dict()
    eq, why = _round_trip_state_dict_eq(builder_sd, grown_sd)
    if not eq:
        return fail("4", f"round-trip weight identity: {why}")
    print(f"(4) state-dict round-trip identical (keys={len(grown_sd)}) : PASS")

    # (5) forward pass on a small random token batch -> finite logits
    torch.manual_seed(0)
    batch = 2
    seq_len = min(16, int(spec.seq_len))
    tokens = torch.randint(0, int(spec.vocab_size), (batch, seq_len))
    try:
        with torch.no_grad():
            logits = grown_net(tokens)
    except Exception as exc:
        return fail("5", f"forward raised: {type(exc).__name__}: {exc}")
    expected_shape = (batch, seq_len, int(spec.vocab_size))
    if tuple(logits.shape) != expected_shape:
        return fail("5", f"logits shape={tuple(logits.shape)} != {expected_shape}")
    if not torch.isfinite(logits).all().item():
        return fail("5", "logits contain non-finite values")
    print(f"(5) forward finite logits shape={tuple(logits.shape)} : PASS")

    # (6) PUBLIC build_grown_base direct call: writes a file, AND the
    # file's on-disk net_state equals the loaded net's state_dict
    # byte-for-byte. Catches a no-op / wrong-path replacement of
    # build_grown_base: the in-memory helper paths in (1) would still
    # pass if the public entry point is broken.
    out_ckpt_public = tmp_dir / "grown_base_public.pt"
    try:
        returned = build_grown_base(
            BASE_CKPT, [lego_spec], spec, out_ckpt_public, device="cpu",
        )
    except Exception as exc:
        return fail("6", f"build_grown_base raised: {type(exc).__name__}: {exc}")
    if Path(returned) != out_ckpt_public or not out_ckpt_public.is_file():
        return fail(
            "6", f"build_grown_base returned {returned} but expected {out_ckpt_public}",
        )
    public_disk = torch.load(
        out_ckpt_public, weights_only=True, map_location="cpu",
    )
    try:
        public_loaded_net, public_loaded_extra = load_grown_base(
            out_ckpt_public, spec, device="cpu",
        )
    except Exception as exc:
        return fail(
            "6",
            f"load_grown_base on a file written by build_grown_base raised: "
            f"{type(exc).__name__}: {exc}",
        )
    eq, why = _round_trip_state_dict_eq(
        public_disk["net_state"], public_loaded_net.state_dict(),
    )
    if not eq:
        return fail(
            "6", f"file-on-disk vs loaded-net state_dict: {why}",
        )
    if len(public_loaded_net.blocks) != expected_total:
        return fail(
            "6",
            f"public load n_blocks={len(public_loaded_net.blocks)} "
            f"(expected {expected_total})",
        )
    print(
        "(6) build_grown_base public entry point writes a file AND "
        "file == loaded state_dict : PASS"
    )

    # (7) extra['committed_lego_specs'] == [_lego_spec_to_dict(lego)]
    # -- catches wrong lego name / extras / gate / ports / order /
    # layers shape.
    expected_committed = [_lego_spec_to_dict(lego_spec)]
    actual_committed = public_loaded_extra.get("committed_lego_specs")
    if actual_committed != expected_committed:
        return fail(
            "7",
            f"committed_lego_specs mismatch: got={actual_committed!r} "
            f"expected={expected_committed!r}",
        )
    print("(7) committed_lego_specs == [_lego_spec_to_dict(lego)] : PASS")

    # (8) extra['base_ckpt_sha256'] == independently-computed sha256
    # -- catches a hard-coded / omitted provenance field.
    expected_sha = _sha256_file(BASE_CKPT)
    actual_sha = public_loaded_extra.get("base_ckpt_sha256")
    if actual_sha != expected_sha:
        return fail(
            "8",
            f"base_ckpt_sha256 mismatch: got={actual_sha!r} expected={expected_sha!r}",
        )
    print("(8) base_ckpt_sha256 == sha256(base_ckpt)             : PASS")

    # (9) identity preservation: grown net logits at mask=0 == base logits.
    # Force the docked gate to 0; the MaskedBlock's blend becomes the
    # IdentityBlock's passthrough. Catches perturbed island weights,
    # nonzero gate, and wrong docking/cross topology.
    from base_loader import load_base as _load_base

    base_net, _ = _load_base(BASE_CKPT, spec, device="cpu")
    iden_net, _ = load_grown_base(out_ckpt_public, spec, device="cpu")
    iden_docked = iden_net.blocks[-1]
    iden_docked.set_mask(0.0)
    with torch.no_grad():
        y_iden = iden_net(tokens).float()
        y_base = base_net(tokens).float()
    if not torch.allclose(y_iden, y_base):
        max_diff = (y_iden - y_base).abs().max().item()
        return fail(
            "9",
            f"identity broken: grown @ mask=0 != base (max abs diff = {max_diff})",
        )
    print("(9) identity preservation at mask=0 == base logits    : PASS")

    # (10) topology / gate / cross sanity on the freshly-docked block.
    # The newly-appended block IS a MaskedBlock(IdentityBlock, LegoBlockImpl)
    # with a learnable gate at ~1e-4; a companion MaskedCross is appended.
    fresh_net, _ = load_grown_base(out_ckpt_public, spec, device="cpu")
    docked = fresh_net.blocks[-1]
    base_branch = getattr(docked, "base", None)
    new_branch = getattr(docked, "new", None)
    if type(docked).__name__ != "MaskedBlock":
        return fail("10", f"newest block type={type(docked).__name__} != MaskedBlock")
    if type(base_branch).__name__ != "IdentityBlock":
        return fail(
            "10", f"docked.base type={type(base_branch).__name__} != IdentityBlock",
        )
    if type(new_branch).__name__ != "LegoBlockImpl":
        return fail(
            "10", f"docked.new type={type(new_branch).__name__} != LegoBlockImpl",
        )
    if not bool(getattr(docked, "_learnable_gate", False)):
        return fail("10", "docked._learnable_gate is False")
    gate_val = float(docked.gate_raw_value())
    if not (1e-5 <= gate_val <= 1e-3):
        return fail("10", f"gate raw value {gate_val} not in [1e-5, 1e-3]")
    if not isinstance(docked.mask, torch.nn.Parameter):
        return fail("10", f"docked.mask is not a Parameter (got {type(docked.mask)})")
    crosses = list(getattr(fresh_net, "cross_connections", []))
    if len(crosses) != expected_total:
        return fail(
            "10",
            f"cross_connections len={len(crosses)} (expected {expected_total})",
        )
    if type(crosses[-1]).__name__ != "MaskedCross":
        return fail(
            "10", f"newest cross type={type(crosses[-1]).__name__} != MaskedCross",
        )
    if tuple(lego_spec.hyper_ports) and (
        not any(p in tuple(lego_spec.hyper_ports) for p in range(base_n_layers))
    ):
        return fail(
            "10",
            f"hyper_ports {lego_spec.hyper_ports} contain no valid base index",
        )
    print(
        "(10) topology MaskedBlock(Identity, Lego) + gate~1e-4 + new cross : PASS"
    )

    # (11) multi-lego: build with TWO distinct legos. Catches a
    # "handles only the first lego" / "reverses the order" bug.
    out_ckpt_multi = tmp_dir / "grown_base_two.pt"
    try:
        build_grown_base(
            BASE_CKPT, [lego_spec, lego_b_spec], spec, out_ckpt_multi, device="cpu",
        )
    except Exception as exc:
        return fail(
            "11", f"build_grown_base with two legos raised: "
            f"{type(exc).__name__}: {exc}",
        )
    if not out_ckpt_multi.is_file():
        return fail("11", f"multi-lego file {out_ckpt_multi} not on disk")
    try:
        multi_net, multi_extra = load_grown_base(
            out_ckpt_multi, spec, device="cpu",
        )
    except Exception as exc:
        return fail(
            "11", f"load_grown_base on multi-lego ckpt raised: "
            f"{type(exc).__name__}: {exc}",
        )
    expected_multi = base_n_layers + 2
    if len(multi_net.blocks) != expected_multi:
        return fail(
            "11",
            f"multi-lego n_blocks={len(multi_net.blocks)} (expected {expected_multi})",
        )
    if len(multi_extra["committed_lego_specs"]) != 2:
        return fail(
            "11",
            f"multi committed count={len(multi_extra['committed_lego_specs'])}",
        )
    expected_order = [_lego_spec_to_dict(lego_spec), _lego_spec_to_dict(lego_b_spec)]
    if multi_extra["committed_lego_specs"] != expected_order:
        return fail(
            "11", f"multi persisted order != input order: got="
            f"{multi_extra['committed_lego_specs']!r}",
        )
    multi_disk = torch.load(
        out_ckpt_multi, weights_only=True, map_location="cpu",
    )
    eq, why = _round_trip_state_dict_eq(
        multi_disk["net_state"], multi_net.state_dict(),
    )
    if not eq:
        return fail("11", f"multi file-on-disk vs loaded state_dict: {why}")
    if len(multi_net.cross_connections) != expected_multi:
        return fail(
            "11",
            f"multi cross_connections len={len(multi_net.cross_connections)} "
            f"(expected {expected_multi})",
        )
    print(
        f"(11) multi-lego build: n_blocks=={expected_multi}, order preserved, "
        "file==loaded : PASS"
    )

    # (12) strict-load rejection: drop a state-dict key and re-save.
    # A non-strict loader would silently accept the mismatch; a strict
    # one MUST reject so a corrupted file fails loud.
    bad_ckpt = tmp_dir / "corrupt_strict.pt"
    payload = torch.load(out_ckpt_public, weights_only=True, map_location="cpu")
    corrupt_state = dict(payload["net_state"])
    first_key = next(iter(corrupt_state))
    del corrupt_state[first_key]
    torch.save(
        {**payload, "net_state": corrupt_state}, bad_ckpt,
    )
    try:
        load_grown_base(bad_ckpt, spec, device="cpu")
    except Exception as exc:
        print(
            f"(12) strict-load REJECTS state-dict missing '{first_key}' "
            f"({type(exc).__name__}) : PASS"
        )
    else:
        return fail(
            "12", "load_grown_base accepted a state-dict with a missing key "
            "(loader is NOT strict)",
        )

    # (13) missing val_stream: a checkpoint with no 'val_stream' in extra
    # must be refused; the anchor / threshold downstream path depends on
    # val_stream being present.
    no_val_ckpt = tmp_dir / "no_val_stream.pt"

    def _drop_val_stream(extra: dict) -> None:
        extra.pop("val_stream", None)

    _save_ckpt_with_mutated_extra(out_ckpt_public, _drop_val_stream, no_val_ckpt)
    try:
        load_grown_base(no_val_ckpt, spec, device="cpu")
    except (ValueError, TypeError, KeyError) as exc:
        print(
            f"(13) missing 'val_stream' in extra REJECTED "
            f"({type(exc).__name__}) : PASS"
        )
    else:
        return fail("13", "load_grown_base accepted a checkpoint without val_stream")

    # (14) malformed metadata: empty committed_lego_specs AND a non-dict
    # entry are both rejected.
    empty_ckpt = tmp_dir / "empty_specs.pt"

    def _empty_specs(extra: dict) -> None:
        extra["committed_lego_specs"] = []

    _save_ckpt_with_mutated_extra(out_ckpt_public, _empty_specs, empty_ckpt)
    try:
        load_grown_base(empty_ckpt, spec, device="cpu")
    except (ValueError, TypeError) as exc:
        print(
            f"(14a) empty committed_lego_specs REJECTED "
            f"({type(exc).__name__}) : PASS"
        )
    else:
        return fail("14a", "load_grown_base accepted empty committed_lego_specs")

    wrong_ckpt = tmp_dir / "wrong_type_specs.pt"

    def _wrong_type_specs(extra: dict) -> None:
        extra["committed_lego_specs"] = [42]

    _save_ckpt_with_mutated_extra(
        out_ckpt_public, _wrong_type_specs, wrong_ckpt,
    )
    try:
        load_grown_base(wrong_ckpt, spec, device="cpu")
    except (ValueError, TypeError) as exc:
        print(
            f"(14b) non-dict committed_lego_specs entry REJECTED "
            f"({type(exc).__name__}) : PASS"
        )
    else:
        return fail(
            "14b", "load_grown_base accepted a non-dict committed_lego_specs entry",
        )

    # (15) island_steps > 0 raises the documented NotImplementedError.
    # Part 1 has no wired training path; refusing loudly is the contract.
    try:
        build_grown_base(
            BASE_CKPT, [lego_spec], spec, tmp_dir / "noop.pt",
            device="cpu", island_steps=1,
        )
    except NotImplementedError:
        print(
            "(15) island_steps>0 raises NotImplementedError : PASS"
        )
    except Exception as exc:
        return fail(
            "15", f"island_steps=1 raised wrong type {type(exc).__name__}: {exc}",
        )
    else:
        return fail(
            "15", "build_grown_base with island_steps=1 returned without raising",
        )

    # (16) input boundary: empty lego_specs and a non-LegoSpec element
    # are both rejected at the builder's input boundary.
    try:
        build_grown_base(
            BASE_CKPT, [], spec, tmp_dir / "noop_empty.pt", device="cpu",
        )
    except ValueError as exc:
        print(
            f"(16a) empty lego_specs REJECTED ({type(exc).__name__}) : PASS"
        )
    except Exception as exc:
        return fail(
            "16a", f"empty lego_specs raised wrong type {type(exc).__name__}: {exc}",
        )
    else:
        return fail("16a", "build_grown_base accepted an empty lego_specs")

    try:
        build_grown_base(
            BASE_CKPT, ["not a lego"], spec, tmp_dir / "noop_wrong.pt", device="cpu",
        )
    except TypeError as exc:
        print(
            f"(16b) non-LegoSpec element REJECTED ({type(exc).__name__}) : PASS"
        )
    except Exception as exc:
        return fail(
            "16b", f"non-LegoSpec element raised wrong type "
            f"{type(exc).__name__}: {exc}",
        )
    else:
        return fail("16b", "build_grown_base accepted a non-LegoSpec element")

    # (17) PUBLIC build_grown_base path: the on-disk val_stream equals a
    # FRESH ``load_base(BASE_CKPT)`` payload byte-for-byte. Phase (3)
    # compared via the lower-level ``save_grown_net`` helper; phase (17)
    # proves the same on the PUBLIC entry point AND against a fresh
    # ``load_base`` call (not the one the builder cached internally).
    from base_loader import load_base as _load_base_fresh

    fresh_base_net, fresh_base_extra = _load_base_fresh(BASE_CKPT, spec, device="cpu")
    del fresh_base_net   # we only need its extra
    if not _val_stream_eq(
        public_loaded_extra["val_stream"], fresh_base_extra["val_stream"],
    ):
        return fail(
            "17",
            "public build_grown_base val_stream != fresh load_base val_stream",
        )
    print(
        "(17) build_grown_base public val_stream == fresh load_base(BASE_CKPT) : PASS"
    )

    # (18) ``committed_lego_specs``[0] matches an INDEPENDENTLY-built
    # reference dict (via stdlib ``dataclasses.asdict``, NOT the
    # implementation's own ``_lego_spec_to_dict``). Catches a broken
    # serializer: a same-module expected value would let any
    # ``_lego_spec_to_dict`` corruption survive (the bug the auditor
    # called out as "self-referential expected").
    expected_independent = _lego_spec_to_dict_independent(lego_spec)
    actual_entry = public_loaded_extra.get("committed_lego_specs", [None])[0]
    if actual_entry != expected_independent:
        return fail(
            "18",
            f"committed_lego_specs[0] != independent dataclasses.asdict reference: "
            f"got={actual_entry!r} expected={expected_independent!r}",
        )
    # Also assert field-by-field so a future schema drift that ADDS a
    # field to one side but not the other is caught (the dict-level
    # equality only catches keys/values that are both wrong the same way).
    required_fields = {
        "name", "layers", "hyper_ports", "gate_type",
        "exit_gate", "exit_gate_max_iters", "extras",
    }
    actual_keys = set(actual_entry.keys())
    if actual_keys != required_fields:
        return fail(
            "18",
            f"committed_lego_specs[0] schema drift: keys={sorted(actual_keys)} "
            f"expected={sorted(required_fields)}",
        )
    print(
        "(18) committed_lego_specs[0] == independent dataclasses.asdict(lego_spec) : PASS"
    )

    # (19) Multi-Lego with SAME attention axis, SAME depth, DIFFERENT
    # hyper_ports: the LIVE rebuilt shell's last TWO modules are the
    # Legos in input order, each carrying the input spec's
    # ``hyper_ports``. A wrong-order or wrong-port mutation survives a
    # metadata-only check but fails here because we read the live
    # ``MaskedBlock.new.spec.hyper_ports``.
    out_ckpt_ports = tmp_dir / "grown_base_same_axis.pt"
    try:
        build_grown_base(
            BASE_CKPT, [sa_spec, sb_spec], spec, out_ckpt_ports, device="cpu",
        )
    except Exception as exc:
        return fail(
            "19", f"build_grown_base (same-axis pair) raised: "
            f"{type(exc).__name__}: {exc}",
        )
    try:
        ports_net, ports_extra = load_grown_base(
            out_ckpt_ports, spec, device="cpu",
        )
    except Exception as exc:
        return fail(
            "19", f"load_grown_base on same-axis ckpt raised: "
            f"{type(exc).__name__}: {exc}",
        )
    if len(ports_net.blocks) != base_n_layers + 2:
        return fail(
            "19",
            f"same-axis n_blocks={len(ports_net.blocks)} "
            f"(expected {base_n_layers + 2})",
        )
    a_live = ports_net.blocks[-2]
    b_live = ports_net.blocks[-1]
    if type(a_live).__name__ != "MaskedBlock" or type(b_live).__name__ != "MaskedBlock":
        return fail(
            "19",
            f"docked block types: "
            f"{type(a_live).__name__}, {type(b_live).__name__} != MaskedBlock, MaskedBlock",
        )
    if type(a_live.new).__name__ != "LegoBlockImpl" or type(b_live.new).__name__ != "LegoBlockImpl":
        return fail(
            "19",
            f"docked.new types: "
            f"{type(a_live.new).__name__}, {type(b_live.new).__name__} "
            "!= LegoBlockImpl, LegoBlockImpl",
        )
    a_live_ports = tuple(a_live.new.spec.hyper_ports)
    b_live_ports = tuple(b_live.new.spec.hyper_ports)
    if a_live_ports != tuple(sa_spec.hyper_ports):
        return fail(
            "19",
            f"first lego live hyper_ports={a_live_ports} "
            f"!= input sa_spec.hyper_ports={tuple(sa_spec.hyper_ports)}",
        )
    if b_live_ports != tuple(sb_spec.hyper_ports):
        return fail(
            "19",
            f"second lego live hyper_ports={b_live_ports} "
            f"!= input sb_spec.hyper_ports={tuple(sb_spec.hyper_ports)}",
        )
    # Also assert live 'name' / 'gate_type' field-by-field: a wrong-order
    # bug that lands the right shapes but wrong metadata inside the lego
    # would still be caught here.
    if str(a_live.new.spec.name) != str(sa_spec.name):
        return fail(
            "19",
            f"first lego live name={a_live.new.spec.name!r} "
            f"!= input {sa_spec.name!r}",
        )
    if str(b_live.new.spec.name) != str(sb_spec.name):
        return fail(
            "19",
            f"second lego live name={b_live.new.spec.name!r} "
            f"!= input {sb_spec.name!r}",
        )
    # Persisted committed_lego_specs must reflect the input order too.
    if ports_extra["committed_lego_specs"] != [
        _lego_spec_to_dict_independent(sa_spec),
        _lego_spec_to_dict_independent(sb_spec),
    ]:
        return fail(
            "19",
            "same-axis persisted committed_lego_specs != input order (independent dict)",
        )
    print(
        f"(19) same-axis multi-Lego: LIVE order preserved, "
        f"ports {a_live_ports} then {b_live_ports} : PASS"
    )

    # (20) Default-gate identity (NO mask forced to 0) + deliberate
    # island-weight perturbation survives the round-trip.
    #
    # The mask=0 identity test in phase (9) cannot catch a builder bug
    # that silently perturbs island weights (the wrapper gate is zero,
    # so the island is invisible). The real gate is ~1e-4: the diff
    # between the grown net at the real gate and the base is TINY but
    # non-zero. A deliberately-perturbed grown net MUST produce a much
    # larger diff; if save/load silently drops the perturbation, the
    # diff stays tiny and this phase fails.
    real_gate_net, _ = load_grown_base(out_ckpt_public, spec, device="cpu")
    torch.manual_seed(0)
    real_gate_tokens = torch.randint(
        0, int(spec.vocab_size), (2, min(16, int(spec.seq_len))),
    )
    with torch.no_grad():
        y_real_gate = real_gate_net(real_gate_tokens).float()
        y_base_again = base_net(real_gate_tokens).float()
    rel_diff_real = float(
        (y_real_gate - y_base_again).norm() / (y_base_again.norm() + 1e-8)
    )
    if rel_diff_real > 1e-2:
        return fail(
            "20",
            f"real-gate grown vs base rel diff={rel_diff_real:.6f} > 1e-2 "
            "(gate init must be ~1e-4; a larger diff means a silent "
            "weight or topology corruption)",
        )
    if rel_diff_real < 1e-8:
        return fail(
            "20",
            f"real-gate grown vs base rel diff={rel_diff_real:.6f} < 1e-8 "
            "(grown net is byte-identical to base at the real gate; "
            "either gate is forced to 0 or the island is not actually wired)",
        )

    pert_ckpt = tmp_dir / "perturbed_island.pt"
    n_perturbed = _save_perturbed_island(out_ckpt_public, real_gate_net, pert_ckpt)
    if n_perturbed < 2:
        return fail(
            "20",
            f"deliberate perturbation touched {n_perturbed} state-dict keys "
            "(expected >= 2: the mask + at least one island weight)",
        )
    try:
        pert_net, _ = load_grown_base(pert_ckpt, spec, device="cpu")
    except Exception as exc:
        return fail(
            "20",
            f"load_grown_base on perturbed ckpt raised: "
            f"{type(exc).__name__}: {exc}",
        )
    with torch.no_grad():
        y_pert = pert_net(real_gate_tokens).float()
    rel_diff_pert = float(
        (y_pert - y_base_again).norm() / (y_base_again.norm() + 1e-8)
    )
    if rel_diff_pert <= 10.0 * rel_diff_real:
        return fail(
            "20",
            f"perturbation not visible after round-trip: "
            f"rel diff grew only {rel_diff_real:.6f} -> {rel_diff_pert:.6f} "
            "(perturbation was dropped at save or load)",
        )
    print(
        f"(20) real-gate identity (rel={rel_diff_real:.2e}) + "
        f"perturbation persistence (rel={rel_diff_pert:.2e}, "
        f"{n_perturbed} keys perturbed) : PASS"
    )

    # (21) Builder rejects a base checkpoint whose ``extra`` lacks
    # ``val_stream``. The grown-base payload contract REQUIRES the
    # original val_stream to be carried forward; loading a base
    # without it and growing it would silently break the anchor /
    # threshold downstream path.
    no_val_base = tmp_dir / "no_val_base.pt"
    _save_ckpt_with_dropped_val_stream(BASE_CKPT, no_val_base)
    try:
        build_grown_base(
            no_val_base, [lego_spec], spec,
            tmp_dir / "grown_no_val.pt", device="cpu",
        )
    except ValueError as exc:
        msg = str(exc)
        if "val_stream" not in msg:
            return fail(
                "21",
                f"missing-val_stream rejection message lacks 'val_stream' keyword: {msg!r}",
            )
        print(
            f"(21) base checkpoint without val_stream REJECTED "
            f"({type(exc).__name__}) : PASS"
        )
    except Exception as exc:
        return fail(
            "21",
            f"build_grown_base on val-stream-less base raised wrong type "
            f"{type(exc).__name__}: {exc}",
        )
    else:
        return fail(
            "21",
            "build_grown_base accepted a base checkpoint whose extra has no val_stream",
        )

    print("\nACCEPT: grown_base GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
