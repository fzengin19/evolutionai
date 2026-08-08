"""Oracle probe (protocol section B).

Given a frozen base network checkpoint, capture the residual-stream state at
every block boundary and fit a per-port linear (ridge) readout of the
network's own next-token logits. The marginal CE gain over a ``prior[-1]``-
only baseline measures how much unique information the earlier ports
contribute -- in the protocol's "eleme/önceliklendirme" (filter / prioritize)
sense.

The contract enforced here is "no training, single forward pass": the base is
never updated. The prior tuple is captured through forward pre-hooks on the
base's cross-connection modules -- the FIRST positional input to each
``MaskedCross.forward`` is exactly the prior index ``i`` the engine calls
``prior[i]`` in ``MindNetwork.forward`` (verified by inspection at
``evolutionai/model/network.py:482-527``). No source file under ``evolutionai/``
or ``scripts/`` is modified, and no monkey-patching of any class is used.

The regression target is the BASE'S OWN NEXT-TOKEN LOGITS at position ``t``
(i.e. ``lm_head(final_norm(post_final_block))[t]``, which is the network's own
prediction for token ``t + 1``). The baseline ridge tries to reproduce those
logits from ``prior[-1]`` alone; the test arm augments the feature vector
with information from ``prior[p]``.

Two source variants per the protocol:

  * ``cumulative`` -- features = concat(prior[-1], prior[p]) as-is
  * ``differenced`` -- features = concat(prior[-1], prior[p] - prior[p-1]);
                          ``p == 0`` keeps the raw ``prior[0]``

Procedure per variant, per port:

  1. Run the frozen base once per split (train / val / test). Capture the
     priors (7 tensors of shape (T, D)) and the gold next-token logits (the
     network's own output, shifted left by 1 = predict token ``t+1`` at ``t``).
  2. At every step ``t`` in 0..T-2, stack features and target is the base's
     own logit at the same ``t``.
  3. Fit ridge ``W = (X^T X + λI)^-1 X^T Y`` on TRAIN.
  4. Sweep λ on VAL, pick the smallest.
  5. EVALUATE CE on TEST (NEVER on train -- a train-split CE is not reported).
  6. ``gain(p) = CE(baseline on TEST) - CE(baseline + port p on TEST)``.

GPU is mandatory per the protocol -- the script hard-fails on CPU.

Inputs:
  runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt
  data/dev.bin

Outputs:
  results/oracle_ranking.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[4]
WORKTREE_PROBE_CODE = (
    REPO_ROOT / "experiments" / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
)
# The scale_1 base is built via the experiment lane's spec seam. The canonical
# loader used by every other scale_1 script lives in that experiment's
# ``base_loader.py`` -- reuse it instead of hand-rolling.
sys.path.insert(0, str(WORKTREE_PROBE_CODE))
sys.path.insert(0, str(REPO_ROOT))

# torch imported at module level so the name is available everywhere;
# CUDA availability is checked in ``main`` (the protocol hard-fails on CPU).
import torch  # noqa: E402
import numpy as np  # noqa: E402

CKPT_PATH = REPO_ROOT / "runs" / "base" / "scale_1" / "checkpoints" / "ckpt_step_0000007914.pt"
DEV_BIN = REPO_ROOT / "data" / "dev.bin"
OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "oracle_ranking.json"

# Window geometry.
SEQ_LEN = 256
WINDOWS_PER_SPLIT = 16
VOCAB_SIZE = 26112
D_MODEL = 192

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


# ---------------------------------------------------------------------------
# Forward-hook capture: prior tensors + per-window gold logits.
# ---------------------------------------------------------------------------
def _capture_for_window(net, tokens_np: np.ndarray, *, device: str) -> dict:
    """Run the frozen base once over a single window and return:
      priors : list[Tensor] of length n_layers, each (T, D), post-cross-conn
      tokens_int64 : (T,) int64
      gold_logits : (T - 1, V) float32 -- the network's own next-token logits
    """
    priors: list = []

    def _make_hook(idx):
        def _hook(module, inputs):
            # inputs is (x, prior); inputs[0] is x.
            priors.append(inputs[0].detach())
        return _hook

    handles = []
    for cross in net.cross_connections:
        handles.append(cross.register_forward_pre_hook(_make_hook(len(handles))))

    # CORRECTED BASELINE (coordinator fix, 2026-07-28).
    # ``prior[i]`` is the state ENTERING block i, so ``prior[-1]`` is the output
    # of the SECOND-TO-LAST block -- one block behind what a docked lego
    # actually receives. Using it as the baseline made the deepest port
    # definitionally identical to the baseline (its measured gain collapsed to
    # -1e-6, which then dragged the Spearman rho to exactly 0). The state a
    # lego consumes is the OUTPUT of the last base block, captured here.
    top_state: list = []

    def _top_hook(module, inputs, output):
        top_state.append(output.detach())

    handles.append(net.blocks[-1].register_forward_hook(_top_hook))

    tokens = torch.from_numpy(tokens_np.astype(np.int64)).to(device).unsqueeze(0)
    priors.clear()
    with torch.no_grad():
        logits = net(tokens)              # (1, T, V)
    for h in handles:
        h.remove()

    if len(top_state) != 1:
        raise RuntimeError(
            f"expected exactly one capture of the final block output; got {len(top_state)}"
        )

    gold_logits = logits[0, :-1].float().contiguous()  # (T-1, V) -- predict t+1 at t
    priors_per_pos = [p[0] for p in priors]              # each (T, D)
    return {
        "priors": priors_per_pos,
        "dock_state": top_state[0][0],                   # (T, D) -- the lego's input
        "tokens": tokens_np.astype(np.int64),
        "gold_logits": gold_logits,
    }


def _capture_split(net, windows: list, *, device: str) -> list:
    """Capture the per-window dict for every window in `windows`."""
    return [_capture_for_window(net, w, device=device) for w in windows]


# ---------------------------------------------------------------------------
# Ridge regression (closed-form) on GPU.
# ---------------------------------------------------------------------------
def _solve_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    """``min ||X W - Y||_F^2 + λ ||W||_F^2`` for W via Cholesky on GPU.

    A small numerical jitter (1e-6 * mean(diag(X^T X))) is added on top of the
    explicit λ to keep the system well-conditioned when the raw ridge sum is
    nearly singular; the protocol's sweep covers the meaningful λ values.
    """
    XtX = X.T @ X
    jitter = 1e-6 * float(XtX.diag().mean().cpu())
    A = XtX + (lam + jitter) * torch.eye(
        XtX.shape[0], dtype=XtX.dtype, device=XtX.device
    )
    rhs = X.T @ Y
    L = torch.linalg.cholesky(A)
    W = torch.cholesky_solve(rhs, L)
    return W


def _predict_ce(W: torch.Tensor, X: torch.Tensor, gold: torch.Tensor) -> float:
    """CE of ``(X @ W)`` predictions against gold next-token ids; chunked to
    keep peak logits memory bounded (8192 * 26112 * 4B ~= 0.85 GB)."""
    n = X.shape[0]
    chunk = 4096
    total_nll = 0.0
    total_n = 0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        logits = X[s:e] @ W
        logits = logits - logits.max(dim=-1, keepdim=True).values
        log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        nll = -log_probs.gather(dim=-1, index=gold[s:e].unsqueeze(-1)).squeeze(-1)
        total_nll += float(nll.sum().cpu())
        total_n += (e - s)
    return total_nll / max(total_n, 1)


# ---------------------------------------------------------------------------
# Feature assembly (per-port). Variants handled here.
# ---------------------------------------------------------------------------
def _stack_features(
    windows: list,
    *,
    p: int | None,
    variant: str,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack features and gold next-token ids across `windows`.

    ``p is None`` => baseline: features = the DOCK STATE only (the output of
    the last base block -- what a docked lego actually receives). This is the
    corrected baseline; ``prior[-1]`` is one block too shallow and made the
    deepest port degenerate with the baseline.
    ``p is int``  => test arm: features = concat(dock_state, source(p)).
    The target is the network's OWN next-token logits (which is what the
    lm_head would output given final_norm + final transition + post-final-
    block, captured once per window).
    """
    feat_parts: list[torch.Tensor] = []
    gold_parts: list[torch.Tensor] = []
    for w in windows:
        priors = w["priors"]
        # drop the LAST position so positions line up with "predict t+1 at t"
        last = w["dock_state"][:-1]                  # (T-1, D) -- corrected baseline
        gold = w["gold_logits"]                      # (T-1, V)
        if p is None:
            x = last
        else:
            port_p = priors[p][:-1]                  # (T-1, D)
            if variant == "cumulative":
                src = port_p
            else:  # differenced
                if p == 0:
                    src = port_p
                else:
                    src = port_p - priors[p - 1][:-1]
            x = torch.cat([last, src], dim=-1)        # (T-1, 2D)
        feat_parts.append(x)
        gold_parts.append(gold)
    X = torch.cat(feat_parts, dim=0).to(device).float()
    Y = torch.cat(gold_parts, dim=0).to(device).float()
    return X, Y


def _gold_ids(windows: list, *, device: str) -> torch.Tensor:
    """Stack the gold next-token ids across windows."""
    parts = [torch.from_numpy(w["tokens"][1:]).long() for w in windows]
    return torch.cat(parts, dim=0).to(device)


# ---------------------------------------------------------------------------
# Per-variant runner.
# ---------------------------------------------------------------------------
def _run_variant(
    *,
    windows_train: list,
    windows_val: list,
    windows_test: list,
    variant: str,
    device: str,
    n_layers: int,
) -> dict:
    """Return ``{baseline: {...}, per_port: {...}}``."""
    print(f"  [{variant}] fitting baseline", flush=True)
    # ---- baseline (prior[-1] only) -----------------------------------------
    X_tr_b, Y_tr_b = _stack_features(windows_train, p=None, variant=variant, device=device)
    X_val_b, Y_val_b = _stack_features(windows_val, p=None, variant=variant, device=device)
    X_te_b, Y_te_b = _stack_features(windows_test, p=None, variant=variant, device=device)
    gold_te_b = _gold_ids(windows_test, device=device)
    gold_val_b = _gold_ids(windows_val, device=device)

    print(
        f"    baseline ridge dims: X={tuple(X_tr_b.shape)}, Y={tuple(Y_tr_b.shape)}",
        flush=True,
    )

    val_ce_per_lambda: dict = {}
    test_ce_per_lambda: dict = {}
    best_val = float("inf")
    selected_lambda: float | None = None
    for lam in LAMBDAS:
        W = _solve_ridge(X_tr_b, Y_tr_b, lam)
        v = _predict_ce(W, X_val_b, gold_val_b)
        t = _predict_ce(W, X_te_b, gold_te_b)
        val_ce_per_lambda[float(lam)] = float(v)
        test_ce_per_lambda[float(lam)] = float(t)
        if v < best_val:
            best_val = v
            selected_lambda = float(lam)
        del W
        torch.cuda.empty_cache()
    baseline_test_ce = float(test_ce_per_lambda[selected_lambda])
    print(
        f"    baseline: best_lambda={selected_lambda}, val_ce={best_val:.6f}, "
        f"test_ce={baseline_test_ce:.6f}",
        flush=True,
    )
    # free baseline memory before per-port arms
    del X_tr_b, Y_tr_b, X_val_b, Y_val_b, X_te_b, Y_te_b
    torch.cuda.empty_cache()

    # ---- per-port test arms -----------------------------------------------
    per_port: dict = {}
    for p in range(n_layers):
        X_tr, Y_tr = _stack_features(windows_train, p=p, variant=variant, device=device)
        X_val, Y_val = _stack_features(windows_val, p=p, variant=variant, device=device)
        X_te, _ = _stack_features(windows_test, p=p, variant=variant, device=device)
        gold_te = _gold_ids(windows_test, device=device)
        gold_val = _gold_ids(windows_val, device=device)

        # Sweep lambda per-arm (the protocol does not require sharing λ
        # across arms).
        val_ce_p: dict = {}
        test_ce_p: dict = {}
        best_v = float("inf")
        sel_lam: float | None = None
        ce_test = None
        for lam in LAMBDAS:
            W = _solve_ridge(X_tr, Y_tr, lam)
            v = _predict_ce(W, X_val, gold_val)
            t = _predict_ce(W, X_te, gold_te)
            val_ce_p[float(lam)] = float(v)
            test_ce_p[float(lam)] = float(t)
            if v < best_v:
                best_v = v
                sel_lam = float(lam)
                ce_test = float(t)
        gain = float(baseline_test_ce - ce_test)
        per_port[p] = {
            "n_features": int(X_tr.shape[1]),
            "best_lambda": sel_lam,
            "best_val_ce": best_v,
            "test_ce": ce_test,
            "gain_vs_baseline_test": gain,
            "val_ce_per_lambda": val_ce_p,
            "test_ce_per_lambda": test_ce_p,
        }
        print(
            f"    port {p}: best_lambda={sel_lam}, val_ce={best_v:.6f}, "
            f"test_ce={ce_test:.6f}, gain={gain:+.6f}",
            flush=True,
        )
        del X_tr, Y_tr, X_val, Y_val, X_te
        torch.cuda.empty_cache()

    return {
        "baseline": {
            "best_lambda": selected_lambda,
            "best_val_ce": best_val,
            "test_ce": baseline_test_ce,
            "val_ce_per_lambda": val_ce_per_lambda,
            "test_ce_per_lambda": test_ce_per_lambda,
            "n_features": int(D_MODEL),
        },
        "per_port": per_port,
    }


# ---------------------------------------------------------------------------
# Window sampling
# ---------------------------------------------------------------------------
def _sample_windows(dev_memmap) -> tuple[list, list, list]:
    """Pick three disjoint subsets of ``WINDOWS_PER_SPLIT`` windows of
    SEQ_LEN tokens from the dev bin. Single contiguous block for
    determinism; seed is fixed."""
    seed = 20260728
    rng = np.random.default_rng(seed)
    n_total = WINDOWS_PER_SPLIT * 3 * SEQ_LEN
    if n_total >= dev_memmap.shape[0]:
        raise ValueError(
            f"need {n_total} tokens but dev.bin has only {dev_memmap.shape[0]}"
        )
    start = int(rng.integers(0, dev_memmap.shape[0] - n_total - 1))
    chunks: list = []
    for k in range(3):
        base = start + k * WINDOWS_PER_SPLIT * SEQ_LEN
        for j in range(WINDOWS_PER_SPLIT):
            cs = base + j * SEQ_LEN
            chunks.append(np.asarray(dev_memmap[cs : cs + SEQ_LEN], dtype=np.int64))
    train = chunks[0 : WINDOWS_PER_SPLIT]
    val = chunks[WINDOWS_PER_SPLIT : 2 * WINDOWS_PER_SPLIT]
    test = chunks[2 * WINDOWS_PER_SPLIT : 3 * WINDOWS_PER_SPLIT]
    return train, val, test


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    if not torch.cuda.is_available():
        sys.stderr.write("CUDA unavailable -- oracle probe is GPU-mandatory by protocol.\n")
        return 2
    device = "cuda"
    print(f"cuda device: {torch.cuda.get_device_name(0)}", flush=True)

    if not CKPT_PATH.exists():
        sys.stderr.write(f"missing checkpoint: {CKPT_PATH}\n")
        return 2
    if not DEV_BIN.exists():
        sys.stderr.write(f"missing dev corpus: {DEV_BIN}\n")
        return 2

    # ---- canonical base load (no source patching) ------------------------
    from base_loader import load_base  # provided by sibling experiment
    from scale_planner import _base_spec_for  # noqa: E402
    from scale_profile import resolve_scale  # noqa: E402

    # The scale_1 base is dim=192 / n_layers=7 / factorized_emb_rank=0 -- the
    # default BASE_RUN_SPEC is dim=448 (the frozen reference). Reuse the
    # experiment-lane spec seam so we LOAD THE EXACT NETWORK THAT WROTE THE
    # CHECKPOINT (the AtomicCheckpointStore load validates dim/vocab/etc.;
    # a mismatch raises SnapshotError before any tensors move).
    prof = resolve_scale(1)
    spec = _base_spec_for(prof)
    net, _extra = load_base(CKPT_PATH, spec=spec, device=device)

    n_layers = int(net.n_layers)
    print(
        f"loaded base: n_layers={n_layers}, dim={net.dim}, vocab={net.vocab_size}",
        flush=True,
    )
    if n_layers != 7 or net.dim != D_MODEL or net.vocab_size != VOCAB_SIZE:
        sys.stderr.write(
            f"protocol assumed 7 layers @ dim {D_MODEL}, vocab {VOCAB_SIZE}; "
            f"got {n_layers} layers @ dim {net.dim}, vocab {net.vocab_size}. "
            f"Refusing to run -- the protocol numbers were quoted for the "
            f"scale_1 anchor; an unexpected arch would make the ridges "
            f"non-comparable across ports.\n"
        )
        return 4

    # ---- sample windows ---------------------------------------------------
    dev_memmap = np.memmap(DEV_BIN, dtype=np.uint16, mode="r")
    train_chunks, val_chunks, test_chunks = _sample_windows(dev_memmap)
    print(
        f"sampled {len(train_chunks)} train / {len(val_chunks)} val / "
        f"{len(test_chunks)} test windows of seq_len={SEQ_LEN}",
        flush=True,
    )

    # ---- capture per-window priors + gold logits --------------------------
    print("forward pass: train", flush=True)
    windows_train = _capture_split(net, train_chunks, device=device)
    print("forward pass: val", flush=True)
    windows_val = _capture_split(net, val_chunks, device=device)
    print("forward pass: test", flush=True)
    windows_test = _capture_split(net, test_chunks, device=device)

    # spot-check that priors were captured
    n_priors_per_window = [len(w["priors"]) for w in windows_test]
    if not all(n == n_layers for n in n_priors_per_window):
        sys.stderr.write(
            f"priors length mismatch: expected {n_layers}, got {n_priors_per_window}\n"
        )
        return 5
    print(
        f"priors captured: {n_layers} layers per window, "
        f"each shape {tuple(windows_test[0]['priors'][0].shape)}; "
        f"gold logits shape {tuple(windows_test[0]['gold_logits'].shape)}",
        flush=True,
    )

    # ---- per-variant analysis --------------------------------------------
    out: dict = {
        "protocol_section": "B (oracle ranking)",
        "checkpoint": str(CKPT_PATH),
        "device": str(torch.cuda.get_device_name(0)),
        "n_layers": n_layers,
        "dim": int(net.dim),
        "vocab_size": int(net.vocab_size),
        "seq_len": SEQ_LEN,
        "windows_per_split": WINDOWS_PER_SPLIT,
        "splits": {
            "train_tokens": int(WINDOWS_PER_SPLIT * SEQ_LEN),
            "val_tokens": int(WINDOWS_PER_SPLIT * SEQ_LEN),
            "test_tokens": int(WINDOWS_PER_SPLIT * SEQ_LEN),
            "note": "3 disjoint contiguous segments from data/dev.bin (seed=20260728)",
        },
        "lambda_grid": list(LAMBDAS),
        "ridge_solver": "Cholesky (X^T X + λI)",
        "regression_target": "base model's own next-token logits (one-hot position t -> token t+1)",
        "variants": {},
    }

    for variant in ("cumulative", "differenced"):
        print(f"=== variant: {variant} ===", flush=True)
        res = _run_variant(
            windows_train=windows_train,
            windows_val=windows_val,
            windows_test=windows_test,
            variant=variant,
            device=device,
            n_layers=n_layers,
        )
        out["variants"][variant] = res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        sys.stderr.write(f"refusing to overwrite existing {OUT_PATH}\n")
        return 3
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
