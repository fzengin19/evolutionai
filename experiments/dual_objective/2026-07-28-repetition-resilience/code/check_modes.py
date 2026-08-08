"""Mandatory pre-run correctness gate (GPU). Run this BEFORE any arm.

Two failure modes here produce a silent, believable null instead of an
error, so both are tested mechanically:

  1. ``ModelBuilder`` falls back to the DEFAULT registry when the injected
     one does not answer ``has()`` for every kind -- both arms would then
     be plain causal softmax and the A/B is guaranteed flat.
  2. An off-by-one in the MNTP alignment would train the diffusion head on
     the wrong target while still producing a plausible loss curve.

Plus scale sanity on the ``1/t`` weighting (a mis-normalised diffusion
loss silently rescales the objective mix) and the routing ratio.

Usage: python experiments/dual_objective/2026-07-28-repetition-resilience/code/check_modes.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dual_axis import count_dual_attention, set_attention_mode  # noqa: E402
from dual_objective_run import (  # noqa: E402
    BASE_VOCAB,
    MASK_ID,
    VOCAB,
    RunConfig,
    build_dual_mode_model,
    route_objectives,
)
from masked_diffusion import corrupt_for_diffusion, masked_diffusion_loss  # noqa: E402


FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA required (GPU tests are mandatory in this project)", file=sys.stderr)
        return 2
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    cfg = RunConfig(seq_len=64, dim=128, layers=2, heads=2, head_dim=64)
    net = build_dual_mode_model(cfg, seed=0).to(device)
    net.eval()

    # 1. The injected registry actually reached every block.
    n_switchable = count_dual_attention(net)
    check(
        "registry_injection",
        n_switchable == cfg.layers,
        f"{n_switchable}/{cfg.layers} blocks carry the switchable attention axis",
    )

    # 2. Future-token leakage: bidirectional MUST see ahead, causal MUST NOT.
    torch.manual_seed(1)
    tokens = torch.randint(0, BASE_VOCAB, (2, cfg.seq_len), device=device)
    probe, future = 20, 25
    altered = tokens.clone()
    altered[:, future] = (altered[:, future] + 101) % BASE_VOCAB

    with torch.no_grad():
        set_attention_mode(net, bidirectional=False)
        causal_delta = (
            (net(tokens)[:, probe] - net(altered)[:, probe]).abs().max().item()
        )
        set_attention_mode(net, bidirectional=True)
        bidir_delta = (
            (net(tokens)[:, probe] - net(altered)[:, probe]).abs().max().item()
        )
        set_attention_mode(net, bidirectional=False)

    check(
        "causal_mode_does_not_see_future",
        causal_delta == 0.0,
        f"max logit change at position {probe} = {causal_delta:.3e} (must be 0)",
    )
    check(
        "bidirectional_mode_sees_future",
        bidir_delta > 1e-4,
        f"max logit change at position {probe} = {bidir_delta:.3e} (must be > 0)",
    )

    # 3. MNTP alignment: a mask at input position j is read out at j-1, and
    #    the standard next-token target there is the ORIGINAL token w[j].
    window = torch.randint(0, BASE_VOCAB, (4, cfg.seq_len + 1), device=device)
    x, y = window[:, :-1], window[:, 1:]
    generator = torch.Generator(device=device).manual_seed(7)
    batch = corrupt_for_diffusion(x, mask_id=MASK_ID, generator=generator, t_min=0.05)
    masked = batch.inputs == MASK_ID
    shift_ok = bool(torch.equal(batch.loss_at[:, :-1], masked[:, 1:]))
    # y[i] == w[i+1] == the ORIGINAL x[i+1]; so the targets gathered at the
    # loss positions must equal the original tokens at the masked positions.
    target_ok = bool(
        torch.equal(y.masked_select(batch.loss_at), x.masked_select(masked))
    )
    check("mntp_shift_alignment", shift_ok, "loss_at[:, i] == masked[:, i+1]")
    check(
        "mntp_target_identity",
        target_ok,
        "target read at position j-1 equals the ORIGINAL token that was masked at j",
    )
    check(
        "position_zero_never_masked",
        not bool(masked[:, 0].any()),
        "input position 0 is never masked (nothing could predict it under MNTP)",
    )
    # A row with no masked token must contribute EXACTLY zero. Forcing a
    # mask onto it and then applying the 1/t weight would inject a spurious
    # term that is largest where 1/t is largest -- so the absence of forcing
    # is itself an invariant worth testing.
    empty_gen = torch.Generator(device=device).manual_seed(5)
    tiny = corrupt_for_diffusion(x, mask_id=MASK_ID, generator=empty_gen, t_min=1e-6)
    unforced = bool(((tiny.inputs == MASK_ID).any(dim=1) == tiny.loss_at.any(dim=1)).all())
    check(
        "zero_mask_rows_are_not_forced",
        unforced,
        "rows that draw no mask stay empty and contribute 0 (unbiased under eq. 4)",
    )

    # 4. 1/t normalisation: at init the diffusion loss must sit at ln(V),
    #    exactly like an untrained AR cross-entropy. An off-by-L or a
    #    missing 1/t shows up here as an order-of-magnitude error.
    set_attention_mode(net, bidirectional=True)

    def _init_diffusion_loss(t_min: float, trials: int = 24) -> float:
        with torch.no_grad():
            losses = []
            for trial in range(trials):
                gen = torch.Generator(device=device).manual_seed(100 + trial)
                b = corrupt_for_diffusion(
                    x, mask_id=MASK_ID, generator=gen, t_min=t_min
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = net(b.inputs)
                losses.append(float(masked_diffusion_loss(logits, y, b).item()))
        return float(np.mean(losses))

    expected = math.log(VOCAB)
    observed = _init_diffusion_loss(0.01)
    set_attention_mode(net, bidirectional=False)
    check(
        "diffusion_loss_scale",
        abs(observed - expected) < 0.6,
        f"mean init diffusion loss {observed:.3f} vs ln(vocab)={expected:.3f} "
        "(an untrained model must sit at ln(V) under the 1/t weighting)",
    )

    # 5. Routing ratio tracks the target mix.
    for alpha in (1.0, 63 / 64, 1 / 8):
        gen = torch.Generator(device="cpu").manual_seed(3)
        flags = [f for _ in range(2000) for f in route_objectives(8, alpha, gen)]
        realised = sum(flags) / len(flags)
        check(
            f"routing_ratio_alpha_{alpha:.4f}",
            abs(realised - alpha) < 0.01,
            f"realised AR fraction {realised:.4f} vs target {alpha:.4f}",
        )

    # 6. Embedding tying and the [MASK] row (council judge point 7).
    #    lm_head.weight IS embed.weight in this build, so the [MASK] row is a
    #    softmax class in BOTH arms and receives gradient in both (pushed
    #    down as a never-correct class in the AR arm). That symmetry is what
    #    keeps the arms comparable; assert it rather than assume it.
    tied = net.lm_head.weight is net.embed.weight
    check(
        "embedding_is_tied",
        tied,
        "lm_head.weight IS embed.weight (so the [MASK] row is shared)",
    )

    def _mask_row_grad(bidirectional: bool) -> float:
        net.zero_grad(set_to_none=True)
        set_attention_mode(net, bidirectional=bidirectional)
        if bidirectional:
            gen = torch.Generator(device=device).manual_seed(31)
            b = corrupt_for_diffusion(x, mask_id=MASK_ID, generator=gen, t_min=0.2)
            loss = masked_diffusion_loss(net(b.inputs), y, b)
        else:
            logits = net(x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1)
            )
        loss.backward()
        value = float(net.embed.weight.grad[MASK_ID].abs().sum().item())
        net.zero_grad(set_to_none=True)
        set_attention_mode(net, bidirectional=False)
        return value

    ar_grad, diffusion_grad = _mask_row_grad(False), _mask_row_grad(True)
    check(
        "mask_row_receives_gradient_in_both_arms",
        ar_grad > 0.0 and diffusion_grad > 0.0,
        f"|grad| on the [MASK] row: AR={ar_grad:.3e}, diffusion={diffusion_grad:.3e} "
        "(tied head -> shared softmax class; symmetric across arms)",
    )

    # 7. The corpus never contains the [MASK] id (it is a NEW row).
    raw = np.memmap(REPO / "data" / "data.bin", dtype=np.uint16, mode="r")
    sample_max = int(np.asarray(raw[: 20_000_000]).max())
    check(
        "mask_id_is_unused_by_corpus",
        sample_max < MASK_ID,
        f"max token id in the first 20M tokens = {sample_max} < MASK_ID={MASK_ID}",
    )

    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
