"""Direct-tied-embedding policy acceptance (CPU; builds small nets, no training, no GPU).
Runs from repo root without a manual PYTHONPATH.

The policy: every newly trained / predictor-data-factory / non-reference-scale base
uses DIRECT tied embeddings (factorized_emb_rank == 0). Low-rank factorization is
legacy compatibility only -- ineligible for a new base -- but its rank>0 rebuild path
stays intact for explicit historical ArchitectureRecords and checkpoints. The
immutable scale-10 / 57M reference keeps rank 320, byte-identical.

  (A) Direct future configuration: the newly-trained-base default resolves rank 0; a
      built direct model has a plain tied embedding/head -- no embed.factor / embed.proj,
      lm_head.weight tied to embed.weight;
  (B) Scale system: resolve_scale(1) is rank 0, built count == the real builder's
      net.num_params; every non-reference/generated scale is rank 0; the arch search
      is a width/depth-only local optimum that never reintroduces rank; training and
      Lego budgets recompute from the MEASURED built count;
  (C) Historical compatibility: resolve_scale(10) stays the immutable rank-320
      reference; an explicit rank>0 ArchitectureRecord still rebuilds + strict-loads;
      a new config cannot inherit the historical rank;
  (D) Isolation: scale_1 writes only under runs/base/scale_1 & results/scale_1; the
      reference dataset (455 rows) stays byte-identical (pinned sha256) and the
      reference checkpoint dir (runs/base/main) is never a scale-1 target.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autonomous_data_loop as ADL  # noqa: E402
import reference_assets as RA  # noqa: E402
import scale_planner as SP  # noqa: E402
import scale_profile as SPR  # noqa: E402
import train_scaled_base as TSB  # noqa: E402
from write_reference_manifest import _sha256  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.config.model import ModelConfig  # noqa: E402
from evolutionai.core.types.records import ArchitectureRecord  # noqa: E402
from evolutionai.model.record import capture, rebuild  # noqa: E402
from evolutionai.model.network import MindNetwork  # noqa: E402
from evolutionai.model.registry import AxisRegistry  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED0_DATASET = RESULTS / "autonomous_growth_dataset.jsonl"
SEED0_SHA256 = "aef05748beb4fa15f41305fd2ca3dd35188b6d43b598a52d66e8416d25702cea"

REF_BUILT = 57_364_307


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def _embed_has_factor_or_proj(net) -> bool:
    return any("factor" in n or "proj" in n for n, _ in net.embed.named_parameters())


def main() -> int:
    checks: list[bool] = []

    # (A) Direct future configuration -------------------------------------------------
    _prof1, spec1 = TSB.scaled_spec(1)
    net1 = build_base_network(spec1)
    embed_weight = getattr(net1.embed, "weight", None)
    tied = embed_weight is not None and net1.lm_head.weight is embed_weight
    checks.append(_check(
        "A newly-trained-base default resolves rank 0 + plain tied embed/head",
        SPR.resolve_scale(1).arch.factorized_emb_rank == 0
        and ModelConfig().factorized_emb_rank == 0
        and spec1.factorized_emb_rank == 0
        and not _embed_has_factor_or_proj(net1)
        and tied,
        f"scale1_rank={SPR.resolve_scale(1).arch.factorized_emb_rank} "
        f"modelcfg_rank={ModelConfig().factorized_emb_rank} tied={tied} "
        f"factor_or_proj={_embed_has_factor_or_proj(net1)}"))

    # (B) Scale system: rank 0 everywhere new; count from the REAL builder ------------
    s1 = SPR.resolve_scale(1)
    built1 = int(net1.num_params)
    p5, p20, p25 = SPR.resolve_scale(5), SPR.resolve_scale(20), SPR.resolve_scale(2.5)
    non_ref_all_rank0 = all(p.arch.factorized_emb_rank == 0 for p in (s1, p5, p20, p25))
    # width/depth-only local optimum for a searched scale: no +/-1 (n_heads, n_layers)
    # neighbor is strictly closer to target, and rank never moves off 0.
    a5 = p5.arch
    tgt5 = p5.target_param_count

    def _count5(h, l):
        spec = SP._base_spec_for(SPR.resolve_scale(5))
        import dataclasses as dc
        s = dc.replace(spec, dim=h * a5.head_dim, n_layers=l, n_heads=h,
                       factorized_emb_rank=0, expected_param_count=0)
        try:
            return int(build_base_network(s).num_params)
        except Exception:  # noqa: BLE001
            return None

    chosen_err = abs(_count5(a5.n_heads, a5.n_layers) - tgt5)
    closer = []
    for dh, dl in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        c = _count5(a5.n_heads + dh, a5.n_layers + dl)
        if c is not None and abs(c - tgt5) < chosen_err:
            closer.append((a5.n_heads + dh, a5.n_layers + dl, c))
    budget = SPR.training_budget_for(s1)
    tpp = SPR._REF_OBSERVED_TOKENS / SPR._REF_BUILT
    expected_tokens = max(1_000_000, round((built1 * tpp) / 1_000_000) * 1_000_000)
    lego = SP.plan_lego_budget(s1, built1)
    checks.append(_check(
        "B scale system: rank 0 new, real-builder count, width/depth-only search",
        s1.arch.factorized_emb_rank == 0
        and built1 == s1.built_param_count == spec1.expected_param_count
        and non_ref_all_rank0
        and not closer
        and budget.target_tokens == expected_tokens
        and lego["base_param_count"] == built1,
        f"built1={built1:,} tokens={budget.target_tokens:,} "
        f"closer={closer} nonref_rank0={non_ref_all_rank0}"))

    # (C) Historical compatibility ----------------------------------------------------
    s10 = SPR.resolve_scale(10)
    hist_ref_ok = (s10.arch.factorized_emb_rank == 320
                   and s10.built_param_count == REF_BUILT == BASE_RUN_SPEC.expected_param_count
                   and s10.validation_status == "validated"
                   and s10.scale_path_id == "scale_10" and SPR.is_reference(s10.scale)
                   and BASE_RUN_SPEC.factorized_emb_rank == 320)
    # an explicit rank>0 ArchitectureRecord still rebuilds + strict-loads
    reg = AxisRegistry.default()
    hist_net = MindNetwork(
        dim=128, vocab_size=512, max_seq_len=64, n_heads=2, head_dim=64,
        block_specs=tuple({"position": "rope", "attention": "softmax", "ffn": "vanilla",
                           "norm": "pre_rms", "cross": "none"} for _ in range(2)),
        cross_specs=tuple({"cross": "none"} for _ in range(2)),
        registry=reg, factorized_emb_rank=32, qk_norm=True, ffn_mult=3)
    rec = capture(hist_net)
    rebuilt = rebuild(rec, reg)
    strict_ok = False
    try:
        rebuilt.load_state_dict(hist_net.state_dict(), strict=True)
        strict_ok = (rec.factorized_emb_rank == 32
                     and rebuilt.factorized_emb_rank == 32
                     and _embed_has_factor_or_proj(hist_net))
    except Exception as exc:  # noqa: BLE001
        print(f"       rank>0 record strict-load raised: {exc!r}")
    no_inherit = (s1.arch.factorized_emb_rank != s10.arch.factorized_emb_rank
                  and s1.arch.factorized_emb_rank == 0
                  and SPR.DIRECT_EMB_RANK == 0
                  and SPR.SCALE10_HISTORICAL_EMB_RANK == 320)
    checks.append(_check(
        "C historical rank-320 reference immutable; rank>0 record rebuilds; no inherit",
        hist_ref_ok and strict_ok and no_inherit,
        f"ref_ok={hist_ref_ok} strict_load={strict_ok} no_inherit={no_inherit}"))

    # (D) Isolation -------------------------------------------------------------------
    p_out, p_man = ADL._resolve_out_names(s1, None, None)
    p_ck = str(ADL._resolve_ckpt_dir(s1, None))
    ref_ck = ADL._resolve_ckpt_dir(s10, None)
    sha_ok = SEED0_DATASET.exists() and _sha256(SEED0_DATASET) == SEED0_SHA256
    checks.append(_check(
        "D scale_1 isolated; reference dataset byte-identical; runs/base/main untouched",
        p_out == "scale_1/dataset.jsonl" and p_man == "scale_1/manifest.json"
        and p_ck == "runs/base/scale_1/checkpoints" and "runs/base/main" not in p_ck
        and ref_ck == RA.resolve_reference_checkpoint().parent
        and sha_ok,
        f"out={p_out} ck={p_ck} ref_ck={ref_ck} sha_ok={sha_ok}"))

    ok = all(checks)
    print(f"\nDIRECT EMBEDDING ACCEPTANCE: {'GREEN' if ok else 'RED'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
