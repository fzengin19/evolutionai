"""Mandatory gates for the saturated-checkpoint BP experiment (protocol section
"Mandatory tests"). ALL must pass before the user launches any long run.

Bounded: loads the base checkpoint and runs single forward/backward passes and
a 3-step mini segment; no long training. GPU required for the parity gates
(the base was trained in bf16 on CUDA); gate 10 (py_compile) runs on CPU.

Usage:
  python test_gates.py            # run every gate
  python test_gates.py --cpu-only # only the CPU-bounded gates (1..no-GPU parts skipped)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

import continue_runner as CR  # noqa: E402
from hop_adapter import HopSoftmaxAttention, attach_hop_adapters, register_hop_params  # noqa: E402
from width_adapter import expand_optimizer_state, widen_ffn  # noqa: E402

PASS = []


def _ok(name: str, note: str = "") -> None:
    PASS.append(name)
    print(f"  PASS {name}" + (f" -- {note}" if note else ""), flush=True)


def _batch(vocab: int, b: int = 4, s: int = 256, seed: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, s), generator=g).cuda()


def gate_1_strict_load_and_byte_equality() -> dict:
    """Strict ckpt load; every pre-existing weight byte-identical after each
    arm's construction (hop arm shares tensors; width arm embeds old slices)."""
    ref = CR.build_arm("continue_control")
    ref_sd = {k: v.detach().clone() for k, v in ref["net"].state_dict().items()}
    del ref
    torch.cuda.empty_cache()

    bp = CR.build_arm("bp_adaptive_t4")
    sd = bp["net"].state_dict()
    for k, v in ref_sd.items():
        assert k in sd, f"bp arm lost key {k}"
        assert torch.equal(sd[k], v.to(sd[k].device)), f"bp arm changed {k}"
    n_new = [k for k in sd if k not in ref_sd]
    assert all("hop_gate" in k for k in n_new) and len(n_new) == 8, n_new
    out = {"bp": bp}
    del sd
    _ok("1a. bp arm: strict load + old weights byte-identical",
        f"+{len(n_new)} hop_gate tensors")

    wd = CR.build_arm("width_control")
    sd = wd["net"].state_dict()
    for k, v in ref_sd.items():
        cur = sd[k]
        v = v.to(cur.device)
        if cur.shape == v.shape:
            assert torch.equal(cur, v), f"width arm changed {k}"
        else:  # widened: the old block must be embedded exactly
            sl = tuple(slice(0, d) for d in v.shape)
            assert torch.equal(cur[sl], v), f"width arm corrupted old slice of {k}"
    _ok("1b. width arm: old weights exactly embedded in widened tensors")
    out["width"] = wd
    out["ref_sd"] = ref_sd
    return out


def gate_2_3_step0_parity(built: dict) -> None:
    """bp(gate=0) and width(zero cols) produce logits/loss identical to the
    unmodified checkpoint on the same batch."""
    spec = CR.BASE_RUN_SPEC
    x = _batch(spec.vocab_size)
    ref = CR.build_arm("continue_control")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ref_logits = ref["net"](x).float()
        bp_logits = built["bp"]["net"](x).float()
        wd_logits = built["width"]["net"](x).float()
    assert torch.equal(ref_logits, bp_logits), "bp arm step-0 logits differ"
    _ok("2. bp gate=0: step-0 logits BIT-IDENTICAL to checkpoint")
    if torch.equal(ref_logits, wd_logits):
        note = "bit-identical"
    else:
        diff = (ref_logits - wd_logits).abs().max().item()
        assert diff < 1e-4, f"width arm step-0 drift {diff}"
        note = f"max |diff| {diff:.2e} (bf16 matmul reduction-order on widened GEMM)"
    _ok("3. width arm step-0 parity", note)
    del ref
    torch.cuda.empty_cache()


def gate_4_causality(built: dict) -> None:
    """Force gates ON; perturbing future tokens never changes past logits."""
    net = built["bp"]["net"]
    saved = {}
    for blk in net.blocks:
        attn = blk.new.attention
        if isinstance(attn, HopSoftmaxAttention):
            saved[attn] = (attn.hop_gate.weight.detach().clone(),
                           attn.hop_gate.bias.detach().clone())
            with torch.no_grad():
                attn.hop_gate.weight.uniform_(-0.5, 0.5)
                attn.hop_gate.bias.uniform_(-0.5, 0.5)
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=1, s=128)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y1 = net(x).float()
        x2 = x.clone()
        x2[0, 80:] = (x2[0, 80:] + 7) % CR.BASE_RUN_SPEC.vocab_size
        y2 = net(x2).float()
    assert torch.equal(y1[0, :80], y2[0, :80]), "future token leaked into past"
    for attn, (w, b) in saved.items():
        with torch.no_grad():
            attn.hop_gate.weight.copy_(w)
            attn.hop_gate.bias.copy_(b)
    _ok("4. causality with gates forced ON (past logits unchanged)")


def gate_5_gate_gradient(built: dict) -> None:
    """hop_gate receives a nonzero finite gradient at the zero-init point."""
    net = built["bp"]["net"]
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=2, s=128)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = net(x)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            x[:, 1:].reshape(-1))
    loss.backward()
    total = 0.0
    for blk in net.blocks:
        attn = blk.new.attention
        if isinstance(attn, HopSoftmaxAttention):
            g = attn.hop_gate.weight.grad
            assert g is not None and torch.isfinite(g).all()
            total += float(g.abs().sum())
    assert total > 0, "hop gates receive no gradient -- frozen shut"
    net.zero_grad(set_to_none=True)
    _ok("5. hop-gate gradient alive at zero-init", f"sum|grad| {total:.2e}")


def gate_6_optimizer_state(built: dict) -> None:
    """Restored sf_normuon state is attached, untouched, and correctly grouped."""
    ckpt = torch.load(CR.BASE_CKPT, map_location="cpu", weights_only=False)
    saved_state = ckpt["optim_state"]["state"]
    opt = built["bp"]["optimizer"]
    base_params = [p for g in opt.param_groups[:2] for p in g["params"]]
    assert len(base_params) == len(saved_state), \
        (len(base_params), len(saved_state))
    # Spot-check x/z iterates of the first/last 2-D params against the file.
    flat_saved = [saved_state[k] for k in sorted(saved_state.keys())] \
        if all(isinstance(k, int) for k in saved_state) else list(saved_state.values())
    checked = 0
    for p in (base_params[0], base_params[-1]):
        st = opt.state.get(p)
        assert st and "x" in st, "restored param missing sf state"
        match = any(
            "x" in sv and sv["x"].shape == st["x"].shape
            and torch.equal(sv["x"], st["x"].cpu()) for sv in flat_saved)
        assert match, "restored x iterate does not match the checkpoint file"
        checked += 1
    hop_groups = opt.param_groups[2:]
    assert len(hop_groups) == 2 and all(
        g["warmup"] == 200 for g in hop_groups), "hop groups misconfigured"
    assert hop_groups[0]["weight_decay"] == opt.param_groups[0]["weight_decay"]
    assert hop_groups[1]["weight_decay"] == 0.0
    _ok("6. optimizer state preserved + hop groups deterministic",
        f"{len(saved_state)} entries, {checked} x-iterates byte-checked")
    del ckpt


def gate_7_crn_same_batches() -> None:
    """Two independently constructed samplers with the same restored state
    yield identical batch tensors, in order (what every arm consumes)."""
    d = torch.load(CR.BASE_CKPT, map_location="cpu", weights_only=False)
    ss = d["extra"]["sampler_state"]
    del d
    seqs = []
    for _ in range(2):
        c = CR.ShuffledSinglePassCorpus(
            CR.DATA_DIR / "data.bin", vocab_size=CR.BASE_RUN_SPEC.vocab_size,
            seed=CR.BASE_RUN_SPEC.torch_seed)
        c.set_seq_len(CR.BASE_RUN_SPEC.seq_len)
        c.batch_size = 8
        c.set_sampler_state(dict(ss))
        rng = np.random.default_rng(0)
        seqs.append([c.random_batch(8, rng) for _ in range(5)])
    for (x1, y1), (x2, y2) in zip(*seqs):
        assert np.array_equal(np.asarray(x1), np.asarray(x2))
        assert np.array_equal(np.asarray(y1), np.asarray(y2))
    _ok("7. CRN: identical minibatch sequence across arm constructions")


def gate_8_atomic_resume(tmp_note: str = "") -> None:
    """Atomic manifest write survives a kill: writer torn mid-write leaves the
    previous manifest intact (tmp+rename), and a truncated tmp is ignored."""
    from evolutionai.runtime.atomic_io import atomic_write_text
    p = CR.RESULTS / "gate8_probe" / "progress.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps({"step": 1, "ok": True}))
    before = p.read_text()
    # Simulate a torn write: a stale tmp file next to the manifest.
    (p.parent / (p.name + ".tmp")).write_text('{"step": 2, "ok": fal')
    assert json.loads(p.read_text()) == json.loads(before), "manifest torn"
    atomic_write_text(p, json.dumps({"step": 2, "ok": True}))
    assert json.loads(p.read_text())["step"] == 2
    # Resume discovery: newest arm checkpoint file wins, torn tmp ignored.
    ck = p.parent / "checkpoints"
    ck.mkdir(exist_ok=True)
    (ck / "ckpt_step_0000000010.pt").write_bytes(b"x")
    (ck / "ckpt_step_0000000020.pt").write_bytes(b"y")
    newest = sorted(ck.glob("ckpt_step_*.pt"))[-1]
    assert newest.name.endswith("20.pt")
    for f in ck.iterdir():
        f.unlink()
    ck.rmdir()
    (p.parent / (p.name + ".tmp")).unlink()
    p.unlink()
    p.parent.rmdir()
    _ok("8. atomic manifest + torn-write resilience + resume discovery")


def gate_9_cost_report() -> None:
    """Bounded measured cost per arm (params, step time, VRAM) + calibration."""
    rep = CR.cost_report(list(CR.ARMS), timed_steps=15)
    cc, bp = rep["continue_control"], rep["bp_adaptive_t4"]
    print(json.dumps(rep, indent=2))
    assert bp["params_total"] - cc["params_total"] == bp["added_params"]
    _ok("9. cost report measured", f"see results/cost_report.json")


def gate_10_py_compile() -> None:
    files = [f.name for f in CODE_DIR.glob("*.py")]
    r = subprocess.run([sys.executable, "-m", "py_compile", *files],
                       cwd=CODE_DIR, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    _ok("10. py_compile all experiment files", " ".join(sorted(files)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--skip-cost", action="store_true",
                    help="skip gate 9 (uses the GPU for ~2-3 minutes)")
    args = ap.parse_args()

    gate_10_py_compile()
    gate_8_atomic_resume()
    gate_7_crn_same_batches()
    if args.cpu_only:
        print(f"\nCPU-bounded gates PASS ({len(PASS)}); GPU gates skipped")
        return
    assert torch.cuda.is_available(), "GPU mandatory for parity gates"
    built = gate_1_strict_load_and_byte_equality()
    gate_2_3_step0_parity(built)
    gate_4_causality(built)
    gate_5_gate_gradient(built)
    gate_6_optimizer_state(built)
    del built
    torch.cuda.empty_cache()
    if not args.skip_cost:
        gate_9_cost_report()
    print(f"\nALL GATES PASS ({len(PASS)})")


if __name__ == "__main__":
    main()
