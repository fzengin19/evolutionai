#!/usr/bin/env python3
"""Grammaticality probes for the base model (BLiMP / CoLA style).

Free-form continuation is a weak signal for a small, early model (it is
fluent but hallucinates), so this measures what the model actually
LEARNED via its own probabilities -- no sampling, deterministic:

  (A) minimal_pairs: assign a higher sentence log-prob to the grammatical
      sentence than to a minimally-different ungrammatical one.
  (B) cloze: rank the correct completion above every distractor.

Both reduce to one primitive -- the total log-probability the model
assigns to a token sequence. Turkish probe data lives in
``data/eval_probes/grammar_tr.json`` (data, not code, so the naming gate
stays clean). CPU by default so a live training run keeps the GPU.

Usage::

    python scripts/eval_probes.py
    python scripts/eval_probes.py --ckpt runs/base/main/checkpoints/ckpt.pt --verbose
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.data.tokenizer import MultrenizerTokenizer
from evolutionai.training.checkpoint import AtomicCheckpointStore

DEFAULT_CKPT_DIR = Path("runs/base/main/checkpoints")
TOKENIZER_ASSETS = Path("data/tokenizer_assets")
DEFAULT_DATA = Path("data/eval_probes/grammar_tr.json")
CLOSING_CKPT_NAME = "ckpt.pt"


def newest_checkpoint(ckpt_dir: Path) -> Path | None:
    periodic = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    closing = ckpt_dir / CLOSING_CKPT_NAME
    candidates = list(periodic)
    if closing.exists():
        candidates.append(closing)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


class Scorer:
    """Total / length-normalized log-prob of a text under the model."""

    def __init__(self, net, tokenizer, *, bos_id, seq_len, device) -> None:
        self._net = net
        self._tok = tokenizer
        self._bos = bos_id
        self._seq_len = int(seq_len)
        self._device = device

    @torch.no_grad()
    def score(self, text: str) -> tuple[float, int]:
        ids = self._tok.encode(text)
        if self._bos is not None:
            ids = [self._bos] + ids
        ids = ids[: self._seq_len]
        if len(ids) < 2:
            return 0.0, 0
        tokens = torch.tensor([ids], dtype=torch.long, device=self._device)
        logits = self._net(tokens)[0].float()  # (seq, vocab)
        logprobs = torch.log_softmax(logits, dim=-1)
        # Sum log p(id[i+1] | id[<=i]) over predictable positions.
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=self._device)
        picked = logprobs[: len(ids) - 1].gather(1, tgt.unsqueeze(1)).squeeze(1)
        total = float(picked.sum())
        return total, len(ids) - 1

    @torch.no_grad()
    def score_many(self, texts: list[str], batch_size: int = 32) -> list[tuple[float, int]]:
        """Batched ``(total log-prob, predicted-token-count)`` per text.

        Padding never affects a row's score: each row sums only its own
        real positions (0..n-1), so the pad id is irrelevant. Batching is
        the difference between a snappy and a multi-minute CPU eval on the
        larger vendored sets. Returning the token count lets a caller
        length-normalize (mandatory when the good/bad candidates differ in
        length -- otherwise raw total measures LENGTH, not capability).
        """
        seqs: list[list[int]] = []
        for text in texts:
            ids = self._tok.encode(text)
            if self._bos is not None:
                ids = [self._bos] + ids
            seqs.append(ids[: self._seq_len])
        out: list[tuple[float, int]] = []
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            maxlen = max((len(s) for s in chunk), default=2)
            maxlen = max(maxlen, 2)
            batch = torch.zeros((len(chunk), maxlen), dtype=torch.long, device=self._device)
            for row, s in enumerate(chunk):
                if s:
                    batch[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=self._device)
            logprobs = torch.log_softmax(self._net(batch).float(), dim=-1)
            for row, s in enumerate(chunk):
                n = len(s)
                if n < 2:
                    out.append((0.0, 0))
                    continue
                tgt = torch.tensor(s[1:n], dtype=torch.long, device=self._device)
                picked = logprobs[row, : n - 1].gather(1, tgt.unsqueeze(1)).squeeze(1)
                out.append((float(picked.sum()), n - 1))
        return out


def run_minimal_pairs(scorer: Scorer, pairs: list[dict], verbose: bool) -> list[dict]:
    by_cat_total: dict[str, list[int]] = defaultdict(list)
    by_cat_norm: dict[str, list[int]] = defaultdict(list)
    for p in pairs:
        gt, gn = scorer.score(p["good"])
        bt, bn = scorer.score(p["bad"])
        ok_total = int(gt > bt)
        ok_norm = int((gt / max(gn, 1)) > (bt / max(bn, 1)))
        by_cat_total[p["category"]].append(ok_total)
        by_cat_norm[p["category"]].append(ok_norm)
        if verbose and not ok_total:
            print(f"    MISS [{p['category']}] good={gt:.1f} < bad={bt:.1f}  "
                  f"| {p['good']}  ///  {p['bad']}")
    rows = _report_categories("(A) MINIMAL PAIRS -- good > bad ?", by_cat_total, baseline=0.5)
    events = [
        {"category": cat, "metric": "minimal_pairs_acc",
         "score": ok / n if n else 0.0, "n": n}
        for cat, ok, n in rows
    ]
    # Length-normalized view (guards against a length confound).
    n_all = sum(len(v) for v in by_cat_norm.values())
    n_ok = sum(sum(v) for v in by_cat_norm.values())
    print(f"    [uzunluk-normalize toplam: {n_ok}/{n_all} = {100*n_ok/max(n_all,1):.1f}%]\n")
    events.append({"category": "OVERALL", "metric": "minimal_pairs_acc_norm",
                   "score": n_ok / n_all if n_all else 0.0, "n": n_all})
    return events


def run_cloze(scorer: Scorer, items: list[dict], verbose: bool) -> list[dict]:
    by_cat: dict[str, list[int]] = defaultdict(list)
    for it in items:
        ctx = it["context"]
        candidates = [it["correct"], *it["distractors"]]
        scored = []
        for w in candidates:
            total, n = scorer.score(f"{ctx} {w}")
            scored.append((total, w))
        best_w = max(scored, key=lambda x: x[0])[1]
        ok = int(best_w == it["correct"])
        by_cat[it["category"]].append(ok)
        if verbose and not ok:
            ranked = ", ".join(f"{w}={t:.1f}" for t, w in sorted(scored, reverse=True))
            print(f"    MISS [{it['category']}] '{ctx} __' -> {best_w} "
                  f"(dogru: {it['correct']})  [{ranked}]")
    n_choices = 1 + len(items[0]["distractors"]) if items else 2
    rows = _report_categories(
        "(B) CLOZE -- correct ranked #1 ?", by_cat, baseline=1.0 / n_choices,
    )
    print()
    return [
        {"category": cat, "metric": "cloze_acc",
         "score": ok / n if n else 0.0, "n": n}
        for cat, ok, n in rows
    ]


def run_minimal_pairs_batched(
    scorer: Scorer, pairs: list[dict], *, title: str, length_norm: bool = False,
) -> list[dict]:
    """Generic minimal-pair accuracy (good > bad) for a vendored set.

    Same primitive as run_minimal_pairs but batched. ``length_norm`` divides
    each sentence's total log-prob by its predicted-token count: mandatory for
    the SEMANTIC/KNOWLEDGE sets where a swapped content word can change the
    token count, so raw totals would measure length rather than plausibility.
    The syntactic BLiMP/TurBLiMP sets keep raw totals (their pairs are
    token-matched), so they pass ``length_norm=False``.
    """
    goods = scorer.score_many([p["good"] for p in pairs])
    bads = scorer.score_many([p["bad"] for p in pairs])

    def _val(total: float, n: int) -> float:
        return total / max(n, 1) if length_norm else total

    by_cat: dict[str, list[int]] = defaultdict(list)
    for p, (gt, gn), (bt, bn) in zip(pairs, goods, bads):
        by_cat[p["category"]].append(int(_val(gt, gn) > _val(bt, bn)))
    rows = _report_categories(title, by_cat, baseline=0.5)
    return [
        {"category": cat, "metric": "minimal_pairs_acc",
         "score": ok / n if n else 0.0, "n": n}
        for cat, ok, n in rows
    ]


# Below this many items a per-category accuracy is statistical noise: the 95%
# binomial half-width at p=0.5 is ~1/sqrt(n), i.e. ~+/-18 points at n=30, so smaller
# categories are flagged so a lucky/unlucky handful is not read as a capability
# change.
_MIN_RELIABLE_N = 30


def _report_categories(
    title: str, by_cat: dict[str, list[int]], baseline: float,
) -> list[tuple[str, int, int]]:
    print(f"  {title}")
    rows: list[tuple[str, int, int]] = []
    total_ok = total_n = 0
    small: list[str] = []
    for cat in sorted(by_cat):
        v = by_cat[cat]
        ok, n = sum(v), len(v)
        total_ok += ok
        total_n += n
        rows.append((cat, ok, n))
        flag = f"  (small n<{_MIN_RELIABLE_N}, ~+/-{100/(n**0.5):.0f}p noise)" if (
            0 < n < _MIN_RELIABLE_N
        ) else ""
        if flag:
            small.append(cat)
        print(f"    {cat:<22} {ok:>2}/{n:<2} = {100*ok/n:5.1f}%{flag}")
    rows.append(("OVERALL", total_ok, total_n))
    print(f"    {'TOPLAM':<22} {total_ok:>2}/{total_n:<2} = "
          f"{100*total_ok/max(total_n,1):5.1f}%   (chance: {100*baseline:.0f}%)")
    if total_n < _MIN_RELIABLE_N:
        print(f"    WARNING: total n={total_n} < {_MIN_RELIABLE_N} -- this score is a "
              f"weak signal (~+/-{100/max(total_n,1)**0.5:.0f}p); do not trust one run.")
    elif small:
        print(f"    WARNING: small-sample categories ({', '.join(small)}) must not be "
              f"read on their own.")
    return rows


def _write_events(
    path: Path, events: list[dict], *, step: int, spec: BaseRunSpec,
    checkpoint: Path, dataset: str,
) -> None:
    """Append machine-readable eval events, one JSON object per line.

    The training runner owns telemetry.jsonl; this offline eval writes its
    OWN file so the single-writer invariant is never violated. Idempotent
    to append: each line stamps the checkpoint + step it measured.
    """
    tokens_per_step = int(spec.micro_batch) * int(spec.accum_steps) * int(spec.seq_len)
    consumed_tokens = int(step) * tokens_per_step
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for ev in events:
            record = {
                "step": int(step),
                "consumed_tokens": consumed_tokens,
                "checkpoint": checkpoint.name,
                "dataset": dataset,
                "category": ev["category"],
                "metric": ev["metric"],
                "score": round(float(ev["score"]), 6),
                "n": int(ev["n"]),
            }
            # Optional capability-ladder metadata (2026-07-05): present only
            # when the event carries it, so pre-existing grammar rows stay
            # byte-identical and the dashboard reads these null-safe.
            for key in ("axis", "chance", "resolves"):
                if ev.get(key) is not None:
                    record[key] = ev[key]
            fh.write(json.dumps(record, ensure_ascii=True) + "\n")
    print(f"# wrote {len(events)} eval events -> {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grammaticality probes (BLiMP/CoLA style).")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--verbose", action="store_true", help="Print every failing item.")
    parser.add_argument(
        "--jsonl-out", type=Path, default=None,
        help="Append machine-readable eval events (one JSON per line) to this file.",
    )
    parser.add_argument(
        "--extra-dir", type=Path, default=Path("data/eval_minimal_pairs"),
        help="Directory of vendored minimal-pair JSON sets (BLiMP/TurBLiMP).",
    )
    parser.add_argument(
        "--run-spec-json", type=str, default=None,
        help="Serialized BaseRunSpec from the checkpoint-producing launcher.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, spec: BaseRunSpec = BASE_RUN_SPEC) -> int:
    args = parse_args(argv)
    if args.run_spec_json is not None:
        try:
            spec = BaseRunSpec(**json.loads(args.run_spec_json))
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"eval_probes: invalid --run-spec-json: {exc}") from exc
    ckpt = args.ckpt if args.ckpt is not None else newest_checkpoint(DEFAULT_CKPT_DIR)
    if ckpt is None or not Path(ckpt).exists():
        print(f"eval_probes: no checkpoint found in {DEFAULT_CKPT_DIR}.", file=sys.stderr)
        return 2
    if not Path(args.data).exists():
        print(f"eval_probes: probe data not found at {args.data}.", file=sys.stderr)
        return 2

    from evolutionai.orchestration.wiring import build_base_network

    net = build_base_network(spec)
    store = AtomicCheckpointStore()
    restored = store.load(path=Path(ckpt), net=net, optim=None, scaler=None)
    step = int(restored.get("step", 0))
    net = net.to(args.device).float().eval()

    tokenizer = MultrenizerTokenizer(TOKENIZER_ASSETS)
    bos_id = tokenizer.special_token_ids.get("<s>")
    scorer = Scorer(
        net, tokenizer, bos_id=bos_id, seq_len=int(spec.seq_len), device=args.device,
    )

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    print(f"# checkpoint: {ckpt}  (step {step})  device={args.device}")
    print(f"# probe set: {args.data}  "
          f"({len(data['minimal_pairs'])} pairs, {len(data['cloze'])} cloze)\n")
    events: list[dict] = []
    events += run_minimal_pairs(scorer, data["minimal_pairs"], args.verbose)
    events += run_cloze(scorer, data["cloze"], args.verbose)
    if args.jsonl_out is not None:
        _write_events(
            args.jsonl_out, events, step=step, spec=spec,
            checkpoint=Path(ckpt), dataset=Path(args.data).stem,
        )
    # Extra vendored minimal-pair sets (BLiMP / TurBLiMP): scored offline and
    # batched, each writing its own dataset rows into the same eval log. One
    # model load covers all sets, so the checkpoint hook logs every metric in
    # a single spawned process.
    if args.extra_dir is not None and Path(args.extra_dir).is_dir():
        for extra_path in sorted(Path(args.extra_dir).glob("*.json")):
            payload = json.loads(extra_path.read_text(encoding="utf-8"))
            name = str(payload.get("dataset", extra_path.stem))
            print(f"\n# extra set: {name}  ({len(payload['pairs'])} pairs)")
            ex_events = run_minimal_pairs_batched(
                scorer, payload["pairs"],
                title=f"[{name}] MINIMAL PAIRS -- good > bad ?",
                length_norm=(payload.get("scoring") == "length_norm"),
            )
            # Carry the set's ladder metadata (axis / chance) onto every row so
            # the dashboard can draw the chance line and group by axis.
            axis, chance = payload.get("axis"), payload.get("chance")
            for ev in ex_events:
                if axis is not None:
                    ev["axis"] = axis
                if chance is not None:
                    ev["chance"] = chance
            if args.jsonl_out is not None:
                _write_events(
                    args.jsonl_out, ex_events, step=step, spec=spec,
                    checkpoint=Path(ckpt), dataset=name,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
