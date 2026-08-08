"""Planner/reporter + the real param-targeted arch SEARCH for a numeric `scale`.

Given a numeric scale, the resolver (`scale_profile.resolve_scale`) delegates the arch
choice to `search_arch_for_target` here: it BUILDS + COUNTS candidate architectures with
the real base builder and picks the one whose MEASURED param count is closest to the
proportional target -- a coordinate descent over (n_heads, n_layers, embed_rank) with
head_dim / seq_len / ffn_mult held fixed. The chosen arch is a coordinate-wise local
optimum: no +/-1 step on any axis is strictly closer to target. It NEVER runs for the
two validated anchors (they short-circuit in the resolver), so the anchors stay exact.

Two planners report a resolved profile (no training, ever):
  * plan_base_config: builds the profile arch, splits params (embedding vs body), and
    reports BOTH the target and the built param scale vs reference (never just target).
  * plan_lego_budget: turns the fractional band into an absolute Lego range, raises the
    floor to the smallest buildable island at this width, checks the depth range.

main(--scale S) writes both as markdown reports under results/scale_<id>/.
"""
from __future__ import annotations

import dataclasses as dc
import sys
from pathlib import Path

# Run from repo root without a manual PYTHONPATH.
for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random_legos as RL  # noqa: E402
import scale_profile as SPR  # noqa: E402
from scale_profile import ArchTarget, ScaleProfile  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Search bounds (a candidate outside these is infeasible / never chosen). The embedding
# rank is NOT a search axis: every searched (non-reference) base is DIRECT TIED
# (factorized_emb_rank == 0); the search moves only width (n_heads) and depth (n_layers).
_HEADS_MAX, _LAYERS_MAX = 64, 128
_SEARCH_BUILD_BUDGET = 400   # backstop: return best-so-far if exceeded


# --------------------------------------------------------------------------
# The real param-targeted arch search (builds + counts; used only off-anchor)
# --------------------------------------------------------------------------

def _spec_for(n_heads, n_layers, *, head_dim, ffn_mult, seq_len):
    """A candidate spec for the search: DIRECT tied embedding (rank 0) is fixed; only
    width/depth vary. The rank is never reintroduced to hit a nominal param target."""
    return dc.replace(BASE_RUN_SPEC, dim=n_heads * head_dim, n_layers=n_layers,
                      n_heads=n_heads, head_dim=head_dim, ffn_mult=ffn_mult,
                      factorized_emb_rank=SPR.DIRECT_EMB_RANK, seq_len=seq_len)


def _built_count(n_heads, n_layers, *, head_dim, ffn_mult, seq_len, cache):
    """Built param count for a candidate arch (cached; None if infeasible to build)."""
    key = (int(n_heads), int(n_layers))
    if key in cache:
        return cache[key]
    val = None
    if 1 <= key[0] <= _HEADS_MAX and 1 <= key[1] <= _LAYERS_MAX:
        try:
            net = build_base_network(_spec_for(*key, head_dim=head_dim, ffn_mult=ffn_mult,
                                               seq_len=seq_len))
            val = int(sum(p.numel() for p in net.parameters()))
        except Exception:  # noqa: BLE001 -- an infeasible arch is skipped, not fatal
            val = None
    cache[key] = val
    return val


def search_arch_for_target(target, *, seed_n_heads, seed_n_layers,
                           head_dim, ffn_mult, seq_len):
    """Coordinate-descent search for the DIRECT-tied arch whose BUILT param count is
    closest to `target`. Only WIDTH (n_heads) and DEPTH (n_layers) move -- the embedding
    rank is fixed at 0 and never searched. Seeds from the caller's log-linear
    (n_heads, n_layers), then takes +/-1 steps on both axes until no neighbor is strictly
    closer -- a coordinate-wise local optimum. Deterministic. Returns
    (ArchTarget, built_param_count, n_builds)."""
    cache: dict[tuple, int | None] = {}

    def cnt(h, l):
        return _built_count(h, l, head_dim=head_dim, ffn_mult=ffn_mult,
                            seq_len=seq_len, cache=cache)

    # The genesis base needs >= 2 layers, so the seed depth floors at 2 (a scale small
    # enough that the log-linear seed asks for 1 layer still resolves to the smallest
    # buildable base, never a 1-layer arch that fails to build).
    cur_h = max(1, min(int(seed_n_heads), _HEADS_MAX))
    cur_l = max(2, min(int(seed_n_layers), _LAYERS_MAX))
    cur_c = cnt(cur_h, cur_l)
    if cur_c is None:                    # fall back to the smallest buildable base (1 head, 2 layers)
        cur_h, cur_l = 1, 2
        cur_c = cnt(cur_h, cur_l)
    if cur_c is None:                    # honor resolve_scale's "any positive scale resolves" contract
        raise SPR.UnsupportedScaleError(
            f"no buildable direct-tied base near target {target:,} "
            f"(the smallest base is a 2-layer dim{head_dim} net)")

    improved = True
    while improved and len(cache) < _SEARCH_BUILD_BUDGET:
        improved = False
        for dh, dl in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nh, nl = cur_h + dh, cur_l + dl
            if nh < 1 or nl < 1:
                continue
            c = cnt(nh, nl)
            if c is not None and abs(c - target) < abs(cur_c - target):
                cur_h, cur_l, cur_c = nh, nl, c
                improved = True
    arch = ArchTarget(dim=cur_h * head_dim, n_layers=cur_l, n_heads=cur_h,
                      head_dim=head_dim, ffn_mult=ffn_mult,
                      factorized_emb_rank=SPR.DIRECT_EMB_RANK, seq_len=seq_len)
    return arch, int(cur_c), len(cache)


# --------------------------------------------------------------------------
# Base config planner
# --------------------------------------------------------------------------

def _base_spec_for(profile: ScaleProfile):
    """A BaseRunSpec with this profile's arch + its MEASURED built count as the strict
    expected_param_count (exact by construction: resolve_scale already built + counted,
    so the generic launcher's num_params == expected guard passes for any scale)."""
    a = profile.arch
    return dc.replace(BASE_RUN_SPEC, dim=a.dim, n_layers=a.n_layers, n_heads=a.n_heads,
                      head_dim=a.head_dim, ffn_mult=a.ffn_mult,
                      factorized_emb_rank=a.factorized_emb_rank, seq_len=a.seq_len,
                      expected_param_count=int(profile.built_param_count))


def _param_breakdown(net) -> dict:
    total = sum(p.numel() for p in net.parameters())
    emb = 0
    for name, p in net.named_parameters():
        n = name.lower()
        if "embed" in n or "lm_head" in n or "tok" in n:
            emb += p.numel()
    return {"total": total, "embedding_like": emb, "body": total - emb}


def plan_base_config(profile: ScaleProfile) -> dict:
    a = profile.arch
    net = build_base_network(_base_spec_for(profile))
    bd = _param_breakdown(net)
    built = bd["total"]
    target = profile.target_param_count
    gap = built - target
    return {
        "scale": profile.scale, "scale_path_id": profile.scale_path_id,
        "validation_status": profile.validation_status,
        "dim": a.dim, "n_layers": a.n_layers, "n_heads": a.n_heads,
        "head_dim": a.head_dim, "ffn_mult": a.ffn_mult,
        "factorized_emb_rank": a.factorized_emb_rank, "seq_len": a.seq_len,
        "vocab_size": BASE_RUN_SPEC.vocab_size,
        "target_param_count": target,
        "built_param_count": built,
        "param_gap": gap,
        "param_gap_pct": (gap / target) if target else 0.0,
        "target_param_scale_vs_reference": profile.target_param_scale_vs_reference,
        "built_param_scale_vs_reference": profile.built_param_scale_vs_reference,
        "param_breakdown": bd,
        "batch_recommendation": (
            "defer to autofit (autofit_target_vram_gb=14.0). A smaller model has more "
            "VRAM headroom than the 57M base's mb128; accum=1. Do NOT pin a number."),
        "rule_ids": dict(profile.rule_ids),
    }


# --------------------------------------------------------------------------
# Lego budget planner
# --------------------------------------------------------------------------

def _min_layer(mult=2.0):
    return {"position": "rope", "attention": "softmax", "ffn": "vanilla",
            "norm": "pre_rms", "cross": "none", "ffn_hidden_mult": mult}


def _buildable_island(profile: ScaleProfile, depth: int, mult: float) -> int:
    base_spec = _base_spec_for(profile)
    spec = LegoSpec(name=f"probe_d{depth}", gate_type=GATE_PLASTIC,
                    layers=tuple(_min_layer(mult) for _ in range(depth)))
    return RL.island_param_count(spec, base_spec)


_BUDGET_CACHE: dict[tuple, dict] = {}


def plan_lego_budget(profile: ScaleProfile, base_param_count: int) -> dict:
    ck = (profile.scale_path_id, int(base_param_count))
    if ck in _BUDGET_CACHE:
        return _BUDGET_CACHE[ck]
    dmin, dmax = profile.lego_depth_range
    naive_min = int(round(profile.lego_param_min_frac * base_param_count))
    naive_max = int(round(profile.lego_param_max_frac * base_param_count))
    buildable_min = _buildable_island(profile, depth=1, mult=2.0)
    effective_min = max(naive_min, buildable_min)
    floor_raised = effective_min > naive_min
    deepest_min = _buildable_island(profile, depth=dmax, mult=2.0)
    depth_range_honored = deepest_min < naive_max

    warnings: list[str] = []
    if floor_raised:
        warnings.append(
            f"FLOOR RAISED: naive {profile.lego_param_min_frac:.4f}x base = {naive_min:,} "
            f"is BELOW the smallest buildable island at dim{profile.arch.dim} "
            f"({buildable_min:,}); floor raised to {effective_min:,} (effective frac "
            f"{effective_min / base_param_count:.4f}).")
    if not depth_range_honored:
        warnings.append(
            f"DEPTH RANGE UNSAFE: cheapest depth-{dmax} block ({deepest_min:,}) does NOT "
            f"fit under the cap ({naive_max:,}); depth {dmax} would be fully excluded.")
    cap_frac = naive_max / base_param_count
    if cap_frac > 0.30:
        warnings.append(
            f"NOTE: the max graft ({naive_max:,}) is {cap_frac:.1%} of the {base_param_count:,} "
            f"base -- the reference band, but a big absolute perturbation at this scale.")

    plan = {
        "scale_path_id": profile.scale_path_id, "base_param_count": base_param_count,
        "naive_min_frac": profile.lego_param_min_frac,
        "naive_max_frac": profile.lego_param_max_frac,
        "naive_min": naive_min, "naive_max": naive_max,
        "buildable_min_depth1": buildable_min,
        "effective_min_lego_params": effective_min, "effective_max_lego_params": naive_max,
        "effective_min_frac": effective_min / base_param_count, "floor_raised": floor_raised,
        "depth_range_honored": depth_range_honored, "cheapest_deepest_block": deepest_min,
        "lego_depth_range": list(profile.lego_depth_range),
        "hyper_port_count_range": list(profile.hyper_port_count_range),
        "probe_ladder": list(profile.probe_ladder),
        "attention_pool": list(RL.ATTENTION_CHOICES), "ffn_pool": list(RL.FFN_CHOICES),
        "norm_pool": list(RL.NORM_CHOICES), "ffn_hidden_mult_pool": list(RL.FFN_HIDDEN_MULT_CHOICES),
        "candidate_mix_policy": dc.asdict(profile.candidate_mix_policy), "warnings": warnings,
    }
    _BUDGET_CACHE[ck] = plan
    return plan


# --------------------------------------------------------------------------
# Markdown reports
# --------------------------------------------------------------------------

def _base_report_md(bc: dict, profile: ScaleProfile) -> str:
    bd = bc["param_breakdown"]
    L = [f"# Scale {bc['scale']} Base Config Plan ({bc['scale_path_id']}, "
         f"{bc['validation_status']})\n",
         "PROPOSAL ONLY -- no training started. The arch was chosen by a real "
         "param-targeted search (built + counted); batch is left to autofit.\n",
         "## Proposed config\n", "| Field | Value |", "|---|---:|",
         f"| dim | {bc['dim']} |", f"| n_layers | {bc['n_layers']} |",
         f"| n_heads | {bc['n_heads']} |", f"| head_dim | {bc['head_dim']} |",
         f"| ffn_mult | {bc['ffn_mult']} |",
         f"| factorized_emb_rank | {bc['factorized_emb_rank']} |",
         f"| seq_len | {bc['seq_len']} |", f"| vocab_size | {bc['vocab_size']} |",
         f"| **target param count** | {bc['target_param_count']:,} |",
         f"| **built param count** | **{bc['built_param_count']:,}** |",
         f"| param gap (built - target) | {bc['param_gap']:,} ({bc['param_gap_pct']:+.1%}) |",
         f"| target scale vs reference | {bc['target_param_scale_vs_reference']:.4f}x |",
         f"| **built scale vs reference** | **{bc['built_param_scale_vs_reference']:.4f}x** |",
         "",
         "## Why built != target\n",
         f"- Embedding-like params (fixed vocab {bc['vocab_size']} x rank "
         f"{bc['factorized_emb_rank']}): **{bd['embedding_like']:,}** "
         f"({bd['embedding_like'] / bd['total']:.0%}). The vocab is a FIXED floor, so a "
         f"small scale lands ABOVE strict proportionality -- the built ratio "
         f"({bc['built_param_scale_vs_reference']:.3f}x) is the truth, not the target "
         f"ratio ({bc['target_param_scale_vs_reference']:.3f}x).",
         f"- Transformer body ({bc['n_layers']} layers x dim {bc['dim']}): "
         f"**{bd['body']:,}** ({bd['body'] / bd['total']:.0%}).\n",
         "## Rule IDs\n", "| axis | rule id |", "|---|---|"]
    L += [f"| {k} | `{v}` |" for k, v in bc["rule_ids"].items()]
    L.append("")
    return "\n".join(L) + "\n"


def _lego_report_md(lb: dict, profile: ScaleProfile) -> str:
    mix = lb["candidate_mix_policy"]
    L = [f"# Scale {profile.scale} Lego Budget Plan ({lb['scale_path_id']})\n",
         "PROPOSAL ONLY. Band held equal to the reference; floor raised to buildable.\n",
         "## Resolved budget\n", "| Field | Value |", "|---|---:|",
         f"| base params (built) | {lb['base_param_count']:,} |",
         f"| naive band (frac) | {lb['naive_min_frac']:.4f} .. {lb['naive_max_frac']:.4f} |",
         f"| naive band (abs) | {lb['naive_min']:,} .. {lb['naive_max']:,} |",
         f"| smallest buildable (depth-1) | {lb['buildable_min_depth1']:,} |",
         f"| **effective min lego params** | **{lb['effective_min_lego_params']:,}** "
         f"(frac {lb['effective_min_frac']:.4f}) |",
         f"| **effective max lego params** | **{lb['effective_max_lego_params']:,}** |",
         f"| floor raised for buildability | {lb['floor_raised']} |",
         f"| depth range | {lb['lego_depth_range']} |",
         f"| cheapest deepest block | {lb['cheapest_deepest_block']:,} "
         f"(fits under cap: {lb['depth_range_honored']}) |",
         f"| hyper port count range | {lb['hyper_port_count_range']} |",
         f"| probe ladder | {lb['probe_ladder']} |", "",
         "## Axis pools (FULL -- evolution space NOT narrowed)\n",
         f"- attention ({len(lb['attention_pool'])}): {', '.join(lb['attention_pool'])}",
         f"- ffn ({len(lb['ffn_pool'])}): {', '.join(lb['ffn_pool'])}",
         f"- norm ({len(lb['norm_pool'])}): {', '.join(lb['norm_pool'])}",
         f"- ffn_hidden_mult: {lb['ffn_hidden_mult_pool']}\n",
         "## Candidate mix policy\n",
         f"- >= {mix['random_least_seen_min_frac']:.0%} random / least-seen coverage",
         f"- <= {mix['predictor_guided_max_frac']:.0%} predictor-guided "
         f"({mix['predictor_source']})\n",
         "## Warnings\n"]
    L += [f"- {w}" for w in lb["warnings"]] or ["- (none)"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Resolve + REPORT a numeric scale (no training). Any positive --scale works: the
    two anchors report their measured arch; every other scale reports a searched arch
    with BOTH target and built ratios."""
    import argparse

    ap = argparse.ArgumentParser(description="Plan + report a scale (no training).")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="positive numeric scale; 1 and 10 are validated anchors, any "
                         "other value is resolved by a real param-targeted arch search.")
    args = ap.parse_args(argv)

    profile = SPR.resolve_scale(args.scale)
    out_dir = RESULTS / profile.scale_path_id
    out_dir.mkdir(parents=True, exist_ok=True)
    bc = plan_base_config(profile)
    lb = plan_lego_budget(profile, bc["built_param_count"])
    base_report = out_dir / "base_config_plan.md"
    lego_report = out_dir / "lego_budget_plan.md"
    base_report.write_text(_base_report_md(bc, profile), encoding="utf-8")
    lego_report.write_text(_lego_report_md(lb, profile), encoding="utf-8")

    print(f"# scale {profile.scale} -> {profile.scale_path_id} [{profile.validation_status}]")
    print(f"# arch: dim{bc['dim']} L{bc['n_layers']} heads{bc['n_heads']}x{bc['head_dim']} "
          f"rank{bc['factorized_emb_rank']} seq{bc['seq_len']}")
    print(f"# params -> built {bc['built_param_count']:,} vs target {bc['target_param_count']:,} "
          f"(gap {bc['param_gap_pct']:+.1%}); built {bc['built_param_scale_vs_reference']:.3f}x "
          f"ref vs target {bc['target_param_scale_vs_reference']:.3f}x")
    print(f"# lego budget -> {lb['effective_min_lego_params']:,} .. "
          f"{lb['effective_max_lego_params']:,}  floor_raised={lb['floor_raised']} "
          f"depth_ok={lb['depth_range_honored']}")
    for w in lb["warnings"]:
        print(f"  ! {w.splitlines()[0]}")
    print(f"# reports -> {base_report}, {lego_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
