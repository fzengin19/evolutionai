"""CAUSAL ABLATION: what does a grown block LOSE if its port connection is cut?

Everything measured so far has been correlational. This is the causal test, and
it is possible because the paired-outcome campaign saved fully-trained treatment
checkpoints (471 of them) in which the block is FULLY integrated (MSG mask 1.0)
-- unlike the cheap probe ladder where the mask sits near 0.02.

First-ever measurement of the connection gate itself (this experiment, prior
step): a freshly built DockingGate has weight RMS EXACTLY 0.000000; the trained
checkpoints have RMS 0.043 (1 port) / 0.046 (2 ports), i.e. about 75% of the
RMS of the lego's own weights. So the gate is opened. Open is not the same as
useful -- hence this ablation.

Method, per checkpoint:
  1. rebuild the frozen base + the docked lego from the campaign's own path
     (load_base + the candidate's LegoSpec + the same dock helper the campaign
     used), then load the trained model_state;
  2. evaluate held-out CE with the gate LIVE;
  3. zero the gate's projection weight -- exactly its init value, so this is
     'the connection was never there' -- and evaluate again on the SAME batches;
  4. delta = CE(cut) - CE(live). Positive means the connection was doing work.

Nothing under evolutionai/ is modified; the experiment is the caller.
"""
from __future__ import annotations

import glob, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SUR = REPO / "experiments" / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
for p in (str(REPO), str(SUR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np, torch, torch.nn.functional as F  # noqa: E402

from base_loader import load_base  # noqa: E402
from scale_planner import _base_spec_for  # noqa: E402
from scale_profile import resolve_scale  # noqa: E402
from resumable_probe_checkpoint import _load_envelope  # noqa: E402
from evolutionai.core.interfaces.lego import LegoSpec  # noqa: E402

R = REPO / "experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1"
CKPTS = R / "probe_campaign_20260717/paired_outcomes/treatment_checkpoints"
OUT = Path(__file__).resolve().parent.parent / "results" / "ablation.jsonl"
# The card is shared with two of the user's runs; the 204 MB allocation that
# OOMed was the logits tensor (batch*seq*vocab*4 = 8*256*26112*4). Same total
# tokens, smaller slices, and CE is accumulated per chunk so full logits for
# the whole batch are never materialised at once.
N_EVAL_BATCHES, BATCH = 48, 2


def _rows():
    out = {}
    for f in (R / "probe_campaign_20260717/dataset.jsonl", R / "dataset.jsonl"):
        if f.is_file():
            for line in f.read_text().splitlines():
                d = json.loads(line)
                out.setdefault(d["candidate_id"], d)
    return out


@torch.no_grad()
def _ce(net, batches):
    tot = 0.0
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(x)
        tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
    return tot / len(batches)


def main():
    assert torch.cuda.is_available(), "GPU-mandatory"
    if OUT.exists() and OUT.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = _rows()
    spec = _base_spec_for(resolve_scale(1))
    dev = np.memmap(REPO / "data" / "dev.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(20260729)
    seq = int(spec.seq_len)
    starts = rng.integers(0, len(dev) - seq - 2, size=N_EVAL_BATCHES * BATCH)
    batches = []
    for i in range(N_EVAL_BATCHES):
        w = np.stack([np.asarray(dev[s:s + seq + 1], dtype=np.int64)
                      for s in starts[i * BATCH:(i + 1) * BATCH]])
        t = torch.from_numpy(w).cuda()
        batches.append((t[:, :-1], t[:, 1:]))

    files = sorted(glob.glob(str(CKPTS / "*.pt")))
    print(f"{len(files)} checkpoint bulundu", flush=True)
    done = 0
    with OUT.open("w") as fh:
        for f in files:
            cid = Path(f).stem
            row = rows.get(cid)
            if row is None:
                continue
            raw = row.get("lego_spec") or {}
            ports = tuple(int(p) for p in (raw.get("hyper_ports") or ()))
            if not ports:
                continue
            try:
                env = _load_envelope(Path(f))
                state = env["model_state"]
                net, _ = load_base(str(REPO / row["base_ckpt_path"]), spec=spec, device="cuda")
                from inject import dock_freeze_island
                cand = type("C", (), {"name": cid, "kind": "reasonable", "pathology": None,
                                      "spec": LegoSpec(name=raw.get("name") or cid,
                                                       layers=tuple(dict(l) for l in raw["layers"]),
                                                       hyper_ports=ports,
                                                       gate_type=raw.get("gate_type") or "plastic")})()
                dock_freeze_island(cand, net, spec)
                missing, unexpected = net.load_state_dict(state, strict=False)
                if any("gate.proj" in k for k in missing):
                    raise RuntimeError(f"gate weights missing for {cid}")
                gate = net.blocks[-1].new.gate.proj.weight
                rms_live = float(gate.detach().float().pow(2).mean().sqrt())
                ce_live = _ce(net, batches)
                saved = gate.detach().clone()
                gate.data.zero_()
                ce_cut = _ce(net, batches)
                gate.data.copy_(saved)
                rec = {"candidate_id": cid, "n_ports": len(ports), "ports": list(ports),
                       "n_steps": env.get("step"), "gate_rms": rms_live,
                       "ce_live": ce_live, "ce_cut": ce_cut, "delta": ce_cut - ce_live}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                done += 1
                if done <= 5 or done % 20 == 0:
                    print(f"  {done:>3} {cid[:22]} ports={ports} rms={rms_live:.4f} "
                          f"CE {ce_live:.4f} -> kesik {ce_cut:.4f}  delta {rec['delta']:+.5f}", flush=True)
                del net, state, env
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"  ATLANDI {cid[:22]}: {type(e).__name__}: {str(e)[:90]}", flush=True)
    print(f"\n{done} aday olculdu -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
