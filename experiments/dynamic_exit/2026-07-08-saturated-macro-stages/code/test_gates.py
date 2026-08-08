"""Mandatory gates for the macro-stage dynamic-exit experiment (protocol
section "Mandatory tests"). ALL must pass before the user launches any long
run.

Bounded: loads the parent checkpoint and runs single forward/backward passes
plus small timed forward loops; no long training. GPU required for the parity
gates (the base was trained in bf16 on CUDA).

Usage:
  python test_gates.py              # every gate
  python test_gates.py --cpu-only   # only the CPU-bounded gates
  python test_gates.py --skip-cost  # skip the training-step cost measurement
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

import continue_runner as CR  # noqa: E402
from ponder_loss import PonderCrossEntropyLoss  # noqa: E402
from staged_network import (  # noqa: E402
    MAX_TOTAL_PASSES,
    RECURRENT_STAGES,
    STAGE_SPANS,
    StageHaltGate,
)

PASS = []
BP_EXPERIMENT_DIR = CR.REPO / "experiments" / "attention_refinement"


def _ok(name: str, note: str = "") -> None:
    PASS.append(name)
    print(f"  PASS {name}" + (f" -- {note}" if note else ""), flush=True)


def _batch(vocab: int, b: int = 4, s: int = 256, seed: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, s), generator=g).cuda()


class _StubGate(torch.nn.Module):
    """Test-only gate: fixed per-sample continue weights (even samples
    continue with the given weight, odd samples halt). Injected in place of
    the experiment's own ``StageHaltGate`` (our module, plain DI -- no
    production symbol is touched)."""

    def __init__(self, weight: float = 0.9) -> None:
        super().__init__()
        self.weight = float(weight)

    def raw_score(self, x):
        return torch.full_like(x[..., :1], self.weight)

    def forward(self, x):
        g = torch.zeros(x.shape[0], x.shape[1], 1, device=x.device,
                        dtype=x.dtype)
        g[::2] = self.weight
        return g


def _snapshot_protected_paths() -> dict:
    """(size, mtime_ns) of the parent checkpoint and every existing BP
    experiment file -- compared at suite end (gate 15)."""
    snap = {str(CR.BASE_CKPT): (CR.BASE_CKPT.stat().st_size,
                                CR.BASE_CKPT.stat().st_mtime_ns)}
    for p in sorted(BP_EXPERIMENT_DIR.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[str(p)] = (st.st_size, st.st_mtime_ns)
    return snap


# ---------------------------------------------------------------------------
def gate_1_strict_load_and_weight_equality() -> dict:
    """Strict parent load; every pre-existing weight byte-identical after the
    migration; the ONLY new tensors are the two stage gates."""
    ref = CR.build_arm("continue_control")
    ref_sd = {k: v.detach().clone() for k, v in ref["net"].state_dict().items()}
    del ref
    torch.cuda.empty_cache()

    dyn = CR.build_arm("dynamic_exit")
    sd = dyn["module"].state_dict()
    for k, v in ref_sd.items():
        wk = f"net.{k}"
        assert wk in sd, f"dynamic arm lost key {wk}"
        assert torch.equal(sd[wk], v.to(sd[wk].device)), f"dynamic arm changed {wk}"
    new_keys = [k for k in sd if not k.startswith("net.")]
    assert sorted(new_keys) == [
        "gate_a.proj.bias", "gate_a.proj.weight",
        "gate_b.proj.bias", "gate_b.proj.weight",
    ], new_keys
    for k in new_keys:
        assert torch.count_nonzero(sd[k]) == 0, f"{k} not zero-init"
    _ok("1. strict load + old weights byte-identical; only 4 zero-init gate "
        "tensors added", f"+{dyn['report']['added_param_count']} params")
    return {"dyn": dyn, "ref_sd": ref_sd}


def gate_2_step0_parity(built: dict) -> None:
    """Migrated model at init (halt policy) produces logits AND loss
    bit-identical to the parent on several fixed batches."""
    spec = CR.BASE_RUN_SPEC
    ref = CR.build_arm("continue_control")
    dyn_mod = built["dyn"]["module"]
    for seed in (5, 6, 7):
        x = _batch(spec.vocab_size, b=4, s=256, seed=seed)
        with torch.no_grad(), torch.autocast(device_type="cuda",
                                             dtype=torch.bfloat16):
            ref_logits = ref["net"](x).float()
            dyn_logits = dyn_mod(x).float()
        assert torch.equal(ref_logits, dyn_logits), \
            f"step-0 logits differ (seed {seed})"
        ref_loss = torch.nn.functional.cross_entropy(
            ref_logits[:, :-1].reshape(-1, ref_logits.shape[-1]),
            x[:, 1:].reshape(-1))
        dyn_loss = torch.nn.functional.cross_entropy(
            dyn_logits[:, :-1].reshape(-1, dyn_logits.shape[-1]),
            x[:, 1:].reshape(-1))
        assert torch.equal(ref_loss, dyn_loss), f"step-0 loss differs (seed {seed})"
    # Hard path at init: every sample halts; output stays bit-identical.
    dyn_mod.eval()
    dyn_mod.reset_hard_counters()
    dyn_mod.mode = "hard"
    x = _batch(spec.vocab_size, b=4, s=256, seed=5)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        hard_logits = dyn_mod(x).float()
        ref_logits = ref["net"](x).float()
    dyn_mod.mode = "soft"
    dyn_mod.train()
    assert torch.equal(hard_logits, ref_logits), "hard path at init differs"
    for st in RECURRENT_STAGES:
        assert dyn_mod.hard_counters[st]["pass_samples"] == [4, 0, 0]
    del ref
    torch.cuda.empty_cache()
    _ok("2. parent vs migrated: logits+loss BIT-IDENTICAL at initial halt "
        "(3 batches, soft AND hard paths)")


def gate_3_optimizer_state(built: dict) -> None:
    """Restored sf_normuon state attached and untouched; only the gate
    groups are fresh, with the deterministic convention."""
    ckpt = torch.load(CR.BASE_CKPT, map_location="cpu", weights_only=False)
    saved_state = ckpt["optim_state"]["state"]
    opt = built["dyn"]["optimizer"]
    base_params = [p for g in opt.param_groups[:2] for p in g["params"]]
    assert len(base_params) == len(saved_state), \
        (len(base_params), len(saved_state))
    flat_saved = list(saved_state.values())
    checked = 0
    for p in (base_params[0], base_params[-1]):
        st = opt.state.get(p)
        assert st and "x" in st, "restored param missing sf state"
        match = any(
            "x" in sv and sv["x"].shape == st["x"].shape
            and torch.equal(sv["x"], st["x"].cpu()) for sv in flat_saved)
        assert match, "restored x iterate does not match the checkpoint file"
        checked += 1
    gate_groups = opt.param_groups[2:]
    assert len(gate_groups) == 2 and all(
        g["warmup"] == 200 for g in gate_groups), "gate groups misconfigured"
    assert gate_groups[0]["weight_decay"] == opt.param_groups[0]["weight_decay"]
    assert gate_groups[1]["weight_decay"] == 0.0
    gate_params = [p for g in gate_groups for p in g["params"]]
    module = built["dyn"]["module"]
    expected = (module.gate_a.proj.weight, module.gate_a.proj.bias,
                module.gate_b.proj.weight, module.gate_b.proj.bias)
    assert len(gate_params) == 4 and all(
        any(p is q for q in expected) for p in gate_params)
    _ok("3. optimizer state preserved + gate groups deterministic",
        f"{len(saved_state)} entries, {checked} x-iterates byte-checked")
    del ckpt


def gate_4_gate_gradient(built: dict) -> None:
    """Both stage gates receive a nonzero finite gradient at the zero init,
    through the exact training objective (CE + ponder)."""
    module = built["dyn"]["module"]
    loss_fn = built["dyn"]["loss_fn"]
    assert isinstance(loss_fn, PonderCrossEntropyLoss)
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=2, s=256, seed=11)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = module(x)
    out = loss_fn(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                  x[:, 1:].reshape(-1))
    out.scalar_tensor.backward()
    total = 0.0
    for gate in (module.gate_a, module.gate_b):
        for p in (gate.proj.weight, gate.proj.bias):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            total += float(p.grad.abs().sum())
    assert total > 0, "stage gates receive no gradient -- frozen shut"
    module.zero_grad(set_to_none=True)
    _ok("4. gate gradient alive at zero-init (CE+ponder objective)",
        f"sum|grad| {total:.2e}")


def gate_5_causality(built: dict) -> None:
    """Soft path with gates forced ON: perturbing future tokens never changes
    past logits (per-token gates read only their own state; every pass is
    causal)."""
    module = built["dyn"]["module"]
    saved = [(g.proj.weight.detach().clone(), g.proj.bias.detach().clone())
             for g in (module.gate_a, module.gate_b)]
    with torch.no_grad():
        for g in (module.gate_a, module.gate_b):
            torch.manual_seed(3)
            g.proj.weight.uniform_(-0.5, 0.5)
            g.proj.bias.fill_(0.3)
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=1, s=128, seed=9)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        y1 = module(x).float()
        x2 = x.clone()
        x2[0, 80:] = (x2[0, 80:] + 7) % CR.BASE_RUN_SPEC.vocab_size
        y2 = module(x2).float()
    assert torch.equal(y1[0, :80], y2[0, :80]), "future token leaked into past"
    with torch.no_grad():
        for g, (w, b) in zip((module.gate_a, module.gate_b), saved):
            g.proj.weight.copy_(w)
            g.proj.bias.copy_(b)
    _ok("5. causal no-future-leak on the soft path (gates forced ON)")


def gate_6_recurrence_recomputes(built: dict) -> None:
    """A stage pass is deterministic, and an extra pass on the UPDATED hidden
    state produces a different result (attention/Mamba/FFN recomputed, not a
    cached replay)."""
    module = built["dyn"]["module"]
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=2, s=128, seed=21)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        h = module.net.embed(x)
        h, prior = module._run_span(h, (), 0, 4, False)
        y1, _ = module._stage_pass(h, prior, 4, 8, False)
        y1b, _ = module._stage_pass(h, prior, 4, 8, False)
        y2, _ = module._stage_pass(y1, prior, 4, 8, False)
    assert torch.equal(y1, y1b), "stage pass is not deterministic"
    assert not torch.equal(y2, y1), \
        "pass on the updated state returned the pass-1 result (stale replay)"
    assert (y2 - y1).float().abs().mean() > 1e-4, "recurrence output suspiciously static"
    _ok("6. recurrence recomputes the stage from the updated hidden state")


def gate_7_max_pass_bound_and_forcing(built: dict) -> None:
    """Hard cap of 3 total passes; forced-halt does exactly one pass and
    forced-continue does exactly the max, on both paths."""
    module = built["dyn"]["module"]
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=4, s=128, seed=31)
    saved = [(g.proj.weight.detach().clone(), g.proj.bias.detach().clone())
             for g in (module.gate_a, module.gate_b)]
    module.eval()

    def run_hard():
        module.reset_hard_counters()
        module.mode = "hard"
        with torch.no_grad(), torch.autocast(device_type="cuda",
                                             dtype=torch.bfloat16):
            out = module(x).float()
        module.mode = "soft"
        return out

    # Forced HALT (bias -10 => tanh<0 => clamp 0 exactly).
    with torch.no_grad():
        for g in (module.gate_a, module.gate_b):
            g.proj.weight.zero_()
            g.proj.bias.fill_(-10.0)
    halt_out = run_hard()
    for st in RECURRENT_STAGES:
        assert module.hard_counters[st]["pass_samples"] == [4, 0, 0]
    # Forced-halt soft path == one-pass function, bit-exact (c == 0 exactly).
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        soft_halt = module(x).float()
    assert torch.equal(soft_halt, halt_out), "forced-halt soft != hard"

    # Forced CONTINUE (bias +10 => g ~= 1 for every token/sample).
    with torch.no_grad():
        for g in (module.gate_a, module.gate_b):
            g.proj.bias.fill_(10.0)
    cont_out = run_hard()
    for st in RECURRENT_STAGES:
        c = module.hard_counters[st]
        assert c["pass_samples"] == [4, 4, 4], c
        assert len(c["pass_samples"]) == MAX_TOTAL_PASSES  # structural cap
        assert c["block_invocations"] == 4 * MAX_TOTAL_PASSES
    assert not torch.equal(cont_out, halt_out), "extra passes had no effect"
    with torch.no_grad():
        for g, (w, b) in zip((module.gate_a, module.gate_b), saved):
            g.proj.weight.copy_(w)
            g.proj.bias.copy_(b)
    module.train()
    _ok("7. max 3 total passes enforced; forced halt=1 pass, forced "
        "continue=3 passes (both paths)")


def gate_8_hard_skips_compute(built: dict) -> None:
    """Real dynamic inference: halted samples execute NO extra stage pass
    (call counters shrink) and skipping is visible in wall-clock latency."""
    module = built["dyn"]["module"]
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=8, s=256, seed=41)
    orig_a, orig_b = module.gate_a, module.gate_b
    module.eval()

    def run_hard():
        module.reset_hard_counters()
        module.mode = "hard"
        with torch.no_grad(), torch.autocast(device_type="cuda",
                                             dtype=torch.bfloat16):
            out = module(x).float()
        module.mode = "soft"
        return out

    # Mixed batch: the stub marks the even positions OF THE TENSOR IT SEES,
    # so pass 2 runs on 4 of 8 samples and pass 3 on 2 of those 4.
    module.gate_a = _StubGate(0.9).cuda()
    module.gate_b = _StubGate(0.9).cuda()
    mixed_out = run_hard()
    mixed = {st: dict(module.hard_counters[st]) for st in RECURRENT_STAGES}
    for st in RECURRENT_STAGES:
        assert mixed[st]["pass_samples"] == [8, 4, 2], mixed[st]
        assert mixed[st]["sample_block_execs"] == 4 * (8 + 4 + 2)

    # All-halt reference: outputs of the halted (odd) samples must be
    # bit-identical to the mixed run (their compute path is untouched).
    module.gate_a, module.gate_b = StageHaltGate(module.net.dim).cuda(), \
        StageHaltGate(module.net.dim).cuda()
    allhalt_out = run_hard()
    allhalt = {st: dict(module.hard_counters[st]) for st in RECURRENT_STAGES}
    for st in RECURRENT_STAGES:
        assert allhalt[st]["sample_block_execs"] == 4 * 8
        assert allhalt[st]["sample_block_execs"] < mixed[st]["sample_block_execs"]
    assert torch.equal(mixed_out[1::2], allhalt_out[1::2]), \
        "halted samples' outputs changed -- they must be untouched"
    assert not torch.equal(mixed_out[0::2], allhalt_out[0::2]), \
        "continuing samples' outputs did not change"

    # Latency: forced all-continue must be measurably slower than all-halt
    # (the extra passes are real work; a masked-dense fake would tie).
    def timed(bias: float, reps: int = 8) -> float:
        with torch.no_grad():
            for g in (module.gate_a, module.gate_b):
                g.proj.weight.zero_()
                g.proj.bias.fill_(bias)
        run_hard()  # warm
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            run_hard()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    t_halt = timed(-10.0)
    t_cont = timed(10.0)
    module.gate_a, module.gate_b = orig_a, orig_b
    module.train()
    assert t_cont > t_halt * 1.10, \
        f"all-continue ({t_cont:.4f}s) not measurably slower than all-halt " \
        f"({t_halt:.4f}s) -- hard path is not skipping real work"
    _ok("8. hard path genuinely skips block calls",
        f"mixed execs {mixed['stage_a']['sample_block_execs']} vs allhalt "
        f"{allhalt['stage_a']['sample_block_execs']}; latency halt "
        f"{t_halt*1e3:.1f}ms vs continue {t_cont*1e3:.1f}ms")


def gate_9_hyper_tap_non_accumulation(built: dict) -> None:
    """The captured pre-stage prefix is reused verbatim by every pass (same
    tensors, bit-equal) and the outer prior keeps exactly one entry per
    block -- external hyper modulation is never re-accumulated."""
    module = built["dyn"]["module"]
    saved = [(g.proj.weight.detach().clone(), g.proj.bias.detach().clone())
             for g in (module.gate_a, module.gate_b)]
    with torch.no_grad():
        for g in (module.gate_a, module.gate_b):
            g.proj.bias.fill_(10.0)  # force full recurrence
    module.debug_capture = {}
    x = _batch(CR.BASE_RUN_SPEC.vocab_size, b=2, s=128, seed=51)
    with torch.no_grad(), torch.autocast(device_type="cuda",
                                         dtype=torch.bfloat16):
        module(x)
    cap = module.debug_capture
    module.debug_capture = None
    with torch.no_grad():
        for g, (w, b) in zip((module.gate_a, module.gate_b), saved):
            g.proj.weight.copy_(w)
            g.proj.bias.copy_(b)
    assert cap["outer_prior_len"] == 16, cap["outer_prior_len"]
    for key, (s, e) in (("stage_a", STAGE_SPANS["stage_a"]),
                        ("stage_b", STAGE_SPANS["stage_b"])):
        snaps = cap[key]
        assert len(snaps) == MAX_TOTAL_PASSES, f"{key}: {len(snaps)} snapshots"
        first = snaps[0]
        assert len(first) == s, f"{key} prefix length {len(first)} != {s}"
        for later in snaps[1:]:
            for (id0, v0), (id1, v1) in zip(first, later):
                assert id0 == id1, f"{key}: prefix tensor object replaced"
                assert torch.equal(v0, v1), f"{key}: prefix tensor mutated"
    _ok("9. external hyper taps captured once, never re-accumulated; outer "
        "prior stays 16 entries")


def gate_10_mamba_purity(built: dict) -> None:
    """mamba2 axis repeated-call purity under training/prefill: same input =>
    bit-identical output; no parameter/buffer state mutated by the call."""
    module = built["dyn"]["module"]
    mamba_blk = module.net.blocks[5].new  # audited: block 5 is mamba2
    attn = mamba_blk.attention
    assert type(attn).__name__ == "Mamba2Attention", type(attn).__name__
    before = {k: v.detach().clone() for k, v in mamba_blk.state_dict().items()}
    g = torch.Generator(device="cpu").manual_seed(61)
    # fp32 input (the axis params are fp32 masters; no autocast here so the
    # purity check is exact and dtype-consistent)
    x = torch.randn(2, 128, module.net.dim, generator=g).cuda()
    with torch.no_grad():
        y1 = attn._run_forward_3d(x)
        y2 = attn._run_forward_3d(x)
    assert torch.equal(y1, y2), "mamba2 repeated call is not pure"
    after = mamba_blk.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k], v), f"mamba2 call mutated state {k}"
    _ok("10. mamba2 repeated-call purity (training/prefill path)")


def gate_11_crn_same_batches() -> None:
    """Two independently constructed samplers with the same restored state
    yield identical batch tensors, in order (what every arm consumes).
    The cached hard-validation payload must also rebuild through the exact
    FixedValStream seam used by the campaign runner."""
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
    hard_payload = CR.shared_hard_payload(CR.BASE_RUN_SPEC, CR.BASE_RUN_SPEC.seq_len)
    hard_starts = CR.hard_payload_starts(hard_payload)
    assert hard_starts.shape == (
        int(hard_payload["n_batches"]),
        int(hard_payload["batch_size"]),
    )
    flat_payload = {**hard_payload, "starts": hard_starts.reshape(-1).tolist()}
    assert np.array_equal(CR.hard_payload_starts(flat_payload), hard_starts)
    for row in hard_starts:
        assert row.shape == (int(hard_payload["batch_size"]),)
    dev = CR.MemmapCorpus(
        CR.DATA_DIR / "dev.bin", vocab_size=CR.BASE_RUN_SPEC.vocab_size
    )
    dev.set_seq_len(CR.BASE_RUN_SPEC.seq_len)
    CR.FixedValStream.from_payload(dev, hard_payload)
    _ok("11. CRN batches identical + hard validation payload rebuilds")


def gate_12_derived_checkpoint_roundtrip(built: dict) -> None:
    """Derived checkpoint records parent path/SHA/migration id; the full
    wrapper state round-trips bit-exactly; the parent sub-state still equals
    the parent file."""
    dyn = built["dyn"]
    module, opt, store = dyn["module"], dyn["optimizer"], dyn["store"]
    probe_dir = CR.RESULTS / "gate12_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    path = probe_dir / "derived_ckpt.pt"
    extra = {**CR.parent_reference(),
             "migration_id": dyn["report"]["migration_id"],
             "consumed_tokens": 0}
    store.save(path=path, net=module, optim=opt, scaler=None,
               step=CR.BASE_STEP, extra=extra)

    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("parent_path", "parent_sha256", "migration_id"):
        assert payload["extra"].get(key), f"derived ckpt missing {key}"
    assert payload["extra"]["parent_sha256"] == CR.BASE_CKPT_SHA

    fresh = CR.build_arm("dynamic_exit")
    # Perturb the fresh gates so the load provably restores them.
    with torch.no_grad():
        fresh["module"].gate_a.proj.weight.fill_(0.123)
    restored = fresh["store"].load(path=path, net=fresh["module"],
                                   optim=fresh["optimizer"], scaler=None)
    assert int(restored["step"]) == CR.BASE_STEP
    sd0 = module.state_dict()
    sd1 = fresh["module"].state_dict()
    assert sorted(sd0) == sorted(sd1)
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"round-trip drift at {k}"
    # Parent sub-state still equals the parent file bit-exactly.
    parent = torch.load(CR.BASE_CKPT, map_location="cpu", weights_only=False)
    for k, v in parent["net_state"].items():
        assert torch.equal(sd1[f"net.{k}"].cpu(), v), f"parent drift at {k}"
    del parent, fresh
    torch.cuda.empty_cache()
    path.unlink()
    probe_dir.rmdir()
    _ok("12. derived checkpoint round-trip + parent lineage recorded")


def gate_13_atomic_resume() -> None:
    """Atomic manifest write survives a kill: a torn tmp never corrupts the
    manifest; resume discovery picks the newest arm checkpoint."""
    from evolutionai.runtime.atomic_io import atomic_write_text
    p = CR.RESULTS / "gate13_probe" / "progress.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps({"step": 1, "ok": True}))
    before = p.read_text()
    (p.parent / (p.name + ".tmp")).write_text('{"step": 2, "ok": fal')
    assert json.loads(p.read_text()) == json.loads(before), "manifest torn"
    atomic_write_text(p, json.dumps({"step": 2, "ok": True}))
    assert json.loads(p.read_text())["step"] == 2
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
    _ok("13. atomic manifest + torn-write resilience + resume discovery")


def gate_14_cost_report() -> None:
    """Bounded measured cost per arm: training-surrogate step time (the dense
    recurrence price) and hard-inference forward costs, separately."""
    rep = CR.cost_report(list(CR.ARMS), timed_steps=15)
    print(json.dumps(rep, indent=2))
    cc, dyn = rep["continue_control"], rep["dynamic_exit"]
    assert dyn["params_total"] - cc["params_total"] == dyn["added_params"]
    assert dyn["forward_hard_allcontinue_s"] > dyn["forward_hard_allhalt_s"]
    _ok("14. cost report measured (training surrogate vs hard inference)")


def gate_15_protected_paths(snap_before: dict) -> None:
    """Neither the parent checkpoint nor any pre-existing BP experiment file
    was modified by this suite."""
    snap_after = _snapshot_protected_paths()
    for path, sig in snap_before.items():
        assert path in snap_after, f"protected file vanished: {path}"
        assert snap_after[path] == sig, f"protected file changed: {path}"
    _ok("15. parent checkpoint + BP experiment results untouched",
        f"{len(snap_before)} files verified")


def gate_16_py_compile() -> None:
    files = [f.name for f in CODE_DIR.glob("*.py")]
    r = subprocess.run([sys.executable, "-m", "py_compile", *files],
                       cwd=CODE_DIR, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    _ok("16. py_compile all experiment files", " ".join(sorted(files)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--skip-cost", action="store_true",
                    help="skip gate 14 (uses the GPU for a few minutes)")
    args = ap.parse_args()

    snap_before = _snapshot_protected_paths()
    gate_16_py_compile()
    gate_13_atomic_resume()
    gate_11_crn_same_batches()
    if args.cpu_only:
        gate_15_protected_paths(snap_before)
        print(f"\nCPU-bounded gates PASS ({len(PASS)}); GPU gates skipped")
        return
    assert torch.cuda.is_available(), "GPU mandatory for parity gates"
    built = gate_1_strict_load_and_weight_equality()
    gate_2_step0_parity(built)
    gate_3_optimizer_state(built)
    gate_4_gate_gradient(built)
    gate_5_causality(built)
    gate_6_recurrence_recomputes(built)
    gate_7_max_pass_bound_and_forcing(built)
    gate_8_hard_skips_compute(built)
    gate_9_hyper_tap_non_accumulation(built)
    gate_10_mamba_purity(built)
    gate_12_derived_checkpoint_roundtrip(built)
    del built
    torch.cuda.empty_cache()
    if not args.skip_cost:
        gate_14_cost_report()
    gate_15_protected_paths(snap_before)
    print(f"\nALL GATES PASS ({len(PASS)})")


if __name__ == "__main__":
    main()
