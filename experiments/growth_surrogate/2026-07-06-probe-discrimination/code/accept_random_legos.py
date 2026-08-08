"""Random-generator acceptance -- mostly CPU-fast; one real dock proves generated
hyper_ports candidates are function-preserving (the overnight-protecting check).

  (A) deterministic: same seed -> identical candidate_id list;
  (B) unique architecture_hash; depth in 1..4; d_model fixed 448;
  (C) all accepted within the param budget; full axis pools are sampled;
  (D) ffn_hidden_mult changes island param_count; presets (no mult) unchanged;
  (E) hyper_ports 1..2, unique, in 0..15;
  (F) REAL dock: generated hyper_ports candidates are identity-safe (identity_pass
      true, gate_delta small);
  (G) over-budget candidates go to the reject log (never counted as samples).
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import random_legos as R  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import Candidate, reasonable_candidates  # noqa: E402

from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402
from evolutionai.config.base_run import BASE_RUN_SPEC as S  # noqa: E402


def _layer(mult=None):
    d = {"position": "rope", "attention": "softmax", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"}
    if mult is not None:
        d["ffn_hidden_mult"] = mult
    return d


def main() -> int:
    cfg = R.GeneratorConfig(target_candidates=40, max_attempts=800, seed=11)
    a = R.generate(cfg)
    b = R.generate(cfg)
    acc = a["accepted"]

    ok_a = [c.candidate_id for c in acc] == [c.candidate_id for c in b["accepted"]]
    print(f"(A) deterministic (same seed)      : {'PASS' if ok_a else 'FAIL'}")

    hashes = [c.architecture_hash for c in acc]
    depths = [c.metadata["depth"] for c in acc]
    dmodels = {c.metadata["d_model"] for c in acc}
    ok_b = (len(set(hashes)) == len(hashes) and all(1 <= d <= 4 for d in depths)
            and dmodels == {448})
    print(f"(B) unique hash + depth 1..4 + d_model 448: {'PASS' if ok_b else 'FAIL'}"
          f"  (d_model={dmodels})")

    pars = [c.metadata["trainable_param_count"] for c in acc]
    attn = {x for c in acc for x in c.metadata["attention_sequence"]}
    ffn = {x for c in acc for x in c.metadata["ffn_kind_sequence"]}
    norm = {x for c in acc for x in c.metadata["norm_sequence"]}
    ok_c = (all(2_000_000 <= p <= 18_000_000 for p in pars)
            and len(attn) >= 5 and len(ffn) >= 3 and len(norm) >= 3)
    print(f"(C) budget + full pools sampled    : {'PASS' if ok_c else 'FAIL'}"
          f"  (attn={len(attn)}/7 ffn={len(ffn)}/4 norm={len(norm)}/4)")

    # (D) ffn_hidden_mult changes param count; preset (no mult) is unchanged
    c2 = R.island_param_count(LegoSpec(name="c2", layers=(_layer(2.0),), gate_type=GATE_PLASTIC))
    c4 = R.island_param_count(LegoSpec(name="c4", layers=(_layer(4.0),), gate_type=GATE_PLASTIC))
    cdef = R.island_param_count(LegoSpec(name="cd", layers=(_layer(),), gate_type=GATE_PLASTIC))
    ok_d = c2 < c4 and cdef == c4        # no mult == default 4x
    print(f"(D) ffn_hidden_mult affects params : {'PASS' if ok_d else 'FAIL'}"
          f"  (mult2={c2} < mult4={c4}, no-mult={cdef})")

    # (E) hyper_ports structure
    ok_e = True
    for c in acc:
        hp = c.metadata["hyper_ports"]
        if not (1 <= len(hp) <= 2 and len(set(hp)) == len(hp) and all(0 <= p < 16 for p in hp)):
            ok_e = False
    print(f"(E) hyper_ports 1..2 unique 0..15  : {'PASS' if ok_e else 'FAIL'}")

    # (F) REAL dock: generated hyper_ports candidates are identity-safe
    withhp = [c for c in acc if c.metadata["hyper_ports"]][:4]
    ok_f = True
    for c in withhp:
        net = build_base_network(S)
        r = dock_and_check(Candidate(c.candidate_id, "reasonable", c.spec), net)
        good = (r.construct_error is None and r.identity_pass
                and r.gate_delta is not None and r.gate_delta < 0.05)
        ok_f = ok_f and good
        print(f"    dock {c.candidate_id} ports={c.metadata['hyper_ports']} "
              f"identity={r.identity_pass} gate_delta={None if r.gate_delta is None else round(r.gate_delta,5)}")
    print(f"(F) generated hyper_ports identity-safe (real dock): {'PASS' if ok_f else 'FAIL'}")

    # (G) over-budget -> reject log
    tiny = R.GeneratorConfig(target_candidates=50, max_attempts=400, seed=11,
                             max_total_trainable_params=3_000_000)
    g = R.generate(tiny)
    # budget rejects fall OUTSIDE [min,max] -- either under 2M (cheap vanilla-FFN /
    # mult-2 combos) or over 3M; NONE should sit inside the band.
    ok_g = (len(g["rejects"]) > 0
            and all(r["reject_reason"] == "param_budget" for r in g["rejects"])
            and all(not (2_000_000 <= rr["trainable_param_count"] <= 3_000_000)
                    for rr in g["rejects"]))
    print(f"(G) out-of-budget -> reject log    : {'PASS' if ok_g else 'FAIL'}"
          f"  ({len(g['rejects'])} rejected)")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g
    print(f"\nRANDOM LEGOS ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
