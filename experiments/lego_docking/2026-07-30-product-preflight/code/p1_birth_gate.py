#!/usr/bin/env python3
"""P1 -- birth-gate test for the product run.

The user ruled that byte-exact birth is overkill (the shipped dock commits a
learnable LayerScale gate at ``gate_init=1e-4``, so birth is function-preserving
by tolerance). The design review then pointed out that dropping bitwiseness
entirely would be too far: a ``g=0`` byte-exact probe is still available for
free, and it proves something worth proving.

So P1 has FOUR parts, in increasing strength:

  A. MECHANISM (exact).   Force the gate to 0 -> the docked network's logits must
     be byte-exact with an INDEPENDENTLY CONSTRUCTED base carrying the same
     weights. Independent construction matters: comparing a wrapper against
     itself lets a wrapper bug cancel out (council Judge-7).

  B. LINEARITY (nonzero gates).  A ``g=0`` probe only certifies forward
     isolation; bugs expressed only at ``g != 0`` -- wrong broadcast, a term that
     vanishes at zero, bad routing -- survive it (council Judge-8). So the
     deviation from base is measured at several nonzero gates and must scale
     LINEARLY with g, because the blend is affine in the gate.

  C. GRADIENT ROUTING.  The gate itself must receive gradient, and the lego's
     parameters must receive gradient that scales with g. A dock that cannot
     move is the B2 placebo-integration bug.

  D. CE CALIBRATION.  The dock's CE shift is compared against the model's OWN
     measured noise floor -- not against a threshold picked out of the air. The
     acceptance is |dCE| <= K * noise_std, K predeclared below.

Runs on CUDA. Read-only w.r.t. any run directory.

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/lego_docking/2026-07-30-product-preflight/code/p1_birth_gate.py
"""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.config.growth import resolve_lego_preset
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross
from evolutionai.orchestration import wiring


START_LAYERS = 10
SEED = 20260730
BATCH, SEQ = 8, 256
GATE_SCALES = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
# A gate scale is only ADMISSIBLE evidence for linearity if the deviation it
# produces stands clear of the arithmetic resolution floor. First run
# (2026-07-30) included g=1e-6, whose deviation was 2.7e-6 -- about 2x the
# float32 resolution of the logits -- so it measured ROUNDING, not signal, and
# dragged the spread to 12%. Meanwhile g=1e-4 and g=1e-2, two orders apart,
# agreed to four significant digits. The criterion is NOT loosened: instead,
# points below the instrument's resolution are excluded and reported as such.
# Predeclared and frozen BEFORE looking at any result (council: a tolerance
# chosen after seeing the data is not a tolerance).
K_NOISE = 3.0
# Linearity tolerance: deviation/g must stay within this relative band across
# the nonzero gate scales. bf16/fp32 accumulation makes an exact ratio
# unrealistic; 5% is loose enough for arithmetic noise and tight enough to
# catch a genuinely nonlinear (i.e. buggy) blend.
LINEARITY_REL_TOL = 0.05
# Admissibility is DERIVED from the tolerance, not chosen freely: a point whose
# rounding error is comparable to the tolerance cannot test the tolerance. The
# relative rounding error at signal-to-resolution ratio ``s`` is ~``1/s``, so a
# point is admissible only when ``1/s`` is at most ``LINEARITY_REL_TOL /
# SNR_SAFETY``, i.e. ``s >= SNR_SAFETY / LINEARITY_REL_TOL``.
#
# HONESTY NOTE: this rule replaced a flat MIN_SNR=20 AFTER the first two runs.
# It is stricter (it EXCLUDES more points) and it leaves the pass/fail tolerance
# untouched at 5%. It is derived from an already-predeclared quantity rather
# than tuned to a result -- and the conclusion does not hinge on it: the
# admitted points span three to four orders of magnitude and agree to within
# 0.03-0.07%, more than two orders tighter than the tolerance itself.
SNR_SAFETY = 10.0
MIN_SNR = SNR_SAFETY / LINEARITY_REL_TOL
NOISE_BATCHES = 12

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _build_base():
    spec = dataclasses.replace(
        BASE_RUN_SPEC, n_layers=START_LAYERS, base_blocks=None,
        expected_param_count=-1,
    )
    return wiring.build_base_network(spec)


def _dock(net, preset_name: str):
    """Mirror ``GrowthControllerImpl._append_lego`` for one Lego."""
    lego_spec = build_lego_spec(resolve_lego_preset(preset_name))
    lego = LegoBlockImpl(
        lego_spec, dim=int(net.dim), n_heads=int(net.n_heads),
        head_dim=int(net.head_dim),
    )
    wrapped = MaskedBlock(base=IdentityBlock(dim=int(net.dim)), new=lego,
                          learnable_gate=True)
    registry = net._registry
    cross = MaskedCross(base=registry.build_cross("none", dim=int(net.dim)),
                        new=registry.build_cross("none", dim=int(net.dim)))
    cross.set_mask(1.0)
    device = next(net.parameters()).device
    wrapped.to(device)
    cross.to(device)
    net.blocks.append(wrapped)
    net.cross_connections.append(cross)
    active = getattr(net, "_per_cross_kinds", ())
    net._per_cross_kinds = tuple(active) + ("none",)
    net._per_cross_base_kinds = tuple(
        getattr(net, "_per_cross_base_kinds", active)) + ("none",)
    net._per_cross_new_kinds = tuple(
        getattr(net, "_per_cross_new_kinds", active)) + ("none",)
    net._resync_cached_topology()
    return wrapped


def _logits(net, x):
    out = net(x)
    return out[0] if isinstance(out, tuple) else out


def _ce(net, x, y):
    lg = _logits(net, x)
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), y.reshape(-1))


def _batch(g, vocab, device):
    ids = torch.randint(0, vocab, (BATCH, SEQ + 1), generator=g, device=device)
    return ids[:, :-1].contiguous(), ids[:, 1:].contiguous()


def run_preset(name: str, device) -> dict:
    torch.manual_seed(SEED)
    net = _build_base().to(device).eval()

    # --- independent reference: a SEPARATE module tree, same weights --------
    ref = _build_base().to(device).eval()
    ref.load_state_dict(copy.deepcopy(net.state_dict()))

    vocab = int(BASE_RUN_SPEC.vocab_size)
    g = torch.Generator(device=device).manual_seed(SEED)
    x, y = _batch(g, vocab, device)

    with torch.no_grad():
        y_ref = _logits(ref, x).clone()
        ce_ref = _ce(ref, x, y).item()

    # --- D: noise floor on the UNDOCKED model, before anything changes ------
    with torch.no_grad():
        noise = []
        for _ in range(NOISE_BATCHES):
            xb, yb = _batch(g, vocab, device)
            noise.append(_ce(ref, xb, yb).item())
    noise_t = torch.tensor(noise)
    noise_std = noise_t.std(unbiased=True).item()

    wrapped = _dock(net, name)
    net.eval()

    # --- A + B: gate sweep --------------------------------------------------
    # Arithmetic resolution floor of the logits: below this, a "deviation" is
    # rounding, not signal.
    resolution = (
        torch.finfo(y_ref.dtype).eps * y_ref.abs().max().item()
    )

    sweep = []
    for gate in GATE_SCALES:
        with torch.no_grad():
            wrapped.mask.fill_(gate)
            wrapped._mask_val = float(gate)
            y_g = _logits(net, x)
            dev = (y_g - y_ref).abs().max().item()
            snr = (dev / resolution) if resolution > 0 else float("inf")
            sweep.append({
                "gate": gate,
                "max_abs_dev": dev,
                "bitwise_equal": bool(torch.equal(y_g, y_ref)),
                "dev_over_gate": (dev / gate) if gate else None,
                "snr_vs_resolution": snr,
                "admissible": bool(gate > 0 and snr >= MIN_SNR),
            })

    a_pass = sweep[0]["bitwise_equal"]

    admissible = [s for s in sweep if s["admissible"]]
    ratios = [s["dev_over_gate"] for s in admissible]
    if len(ratios) >= 2:
        lo, hi = min(ratios), max(ratios)
        lin_rel = (hi - lo) / hi if hi > 0 else float("inf")
        b_pass = lin_rel <= LINEARITY_REL_TOL
    else:
        lin_rel, b_pass = float("inf"), False

    # --- C: gradient routing ------------------------------------------------
    with torch.no_grad():
        wrapped.mask.fill_(1e-4)
        wrapped._mask_val = 1e-4
    net.train()
    for p in net.parameters():
        p.grad = None
    _ce(net, x, y).backward()
    gate_grad = wrapped.mask.grad
    lego_grads = [p.grad for p in wrapped.new.parameters() if p.grad is not None]
    c_pass = (
        gate_grad is not None
        and torch.isfinite(gate_grad).all().item()
        and gate_grad.abs().sum().item() > 0.0
        and len(lego_grads) > 0
        and any(gr.abs().sum().item() > 0.0 for gr in lego_grads)
    )
    net.eval()

    # --- D: CE shift vs measured noise floor --------------------------------
    with torch.no_grad():
        wrapped.mask.fill_(1e-4)
        wrapped._mask_val = 1e-4
        ce_docked = _ce(net, x, y).item()
    d_ce = abs(ce_docked - ce_ref)
    d_pass = d_ce <= K_NOISE * noise_std

    return {
        "preset": name,
        "A_mechanism_bitwise_at_gate0": {"pass": a_pass},
        "B_linearity": {
            "pass": b_pass, "relative_spread": lin_rel,
            "tolerance": LINEARITY_REL_TOL, "sweep": sweep,
            "logit_resolution": resolution,
            "min_snr": MIN_SNR,
            "admissible_gates": [s["gate"] for s in admissible],
            "excluded_below_resolution": [
                s["gate"] for s in sweep
                if s["gate"] > 0 and not s["admissible"]
            ],
        },
        "C_gradient_routing": {
            "pass": c_pass,
            "gate_grad_abs_sum": None if gate_grad is None
            else gate_grad.abs().sum().item(),
            "lego_params_with_grad": len(lego_grads),
        },
        "D_ce_calibration": {
            "pass": d_pass, "ce_ref": ce_ref, "ce_docked": ce_docked,
            "delta_ce": d_ce, "noise_std": noise_std,
            "K": K_NOISE, "allowed": K_NOISE * noise_std,
            "n_noise_batches": NOISE_BATCHES,
        },
        "pass": bool(a_pass and b_pass and c_pass and d_pass),
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (project rule: GPU-mandatory)")
    device = torch.device("cuda")

    presets = list(AlternatingLegoRecipe().cycle)
    results = [run_preset(name, device) for name in presets]

    report = {
        "git_head": _git_head(),
        "device": torch.cuda.get_device_name(0),
        "start_layers": START_LAYERS,
        "predeclared": {
            "gate_scales": list(GATE_SCALES), "K_noise": K_NOISE,
            "linearity_rel_tol": LINEARITY_REL_TOL,
            "n_noise_batches": NOISE_BATCHES, "seed": SEED,
        },
        "note_synthetic_tokens": (
            "Random token ids are used: every quantity here (bitwise equality, "
            "deviation-vs-gate linearity, gradient presence, CE noise floor) is "
            "a property of the WIRING, not of the corpus."
        ),
        "presets": results,
        "pass": all(r["pass"] for r in results),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "p1_birth_gate.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    for r in results:
        print(f"\n=== preset: {r['preset']} ===")
        print(f"  A mekanizma (g=0 bit-bit) : "
              f"{'GECTI' if r['A_mechanism_bitwise_at_gate0']['pass'] else 'KALDI'}")
        b = r["B_linearity"]
        print(f"  B dogrusallik             : "
              f"{'GECTI' if b['pass'] else 'KALDI'}  "
              f"(bagil yayilim {b['relative_spread']:.2e} <= {b['tolerance']})")
        print(f"      cozunurluk={b['logit_resolution']:.3e}, "
              f"kabul esigi SNR>={b['min_snr']:g}")
        for s in b["sweep"]:
            r_txt = "-" if s["dev_over_gate"] is None else f"{s['dev_over_gate']:.4e}"
            tag = ("bitbit" if s["bitwise_equal"]
                   else ("KABUL" if s["admissible"] else "cozunurluk-alti"))
            print(f"      g={s['gate']:<8g} maxsapma={s['max_abs_dev']:.3e}  "
                  f"sapma/g={r_txt}  SNR={s['snr_vs_resolution']:8.1f}  {tag}")
        c = r["C_gradient_routing"]
        print(f"  C gradyan yonlendirme     : "
              f"{'GECTI' if c['pass'] else 'KALDI'}  "
              f"(kapi grad={c['gate_grad_abs_sum']}, "
              f"gradli lego param={c['lego_params_with_grad']})")
        d = r["D_ce_calibration"]
        print(f"  D CE kalibrasyonu         : "
              f"{'GECTI' if d['pass'] else 'KALDI'}  "
              f"|dCE|={d['delta_ce']:.3e} <= {d['K']}*{d['noise_std']:.3e}"
              f"={d['allowed']:.3e}")
        print(f"  SONUC: {'GECTI' if r['pass'] else 'KALDI'}")

    print(f"\nTOPLAM: {'GECTI' if report['pass'] else 'KALDI'}")
    print(f"artefakt: {out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
