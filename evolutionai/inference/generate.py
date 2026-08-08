"""Sampling-based generation (top-k / nucleus / no-repeat-ngram).

``SamplingGenerator`` implements the ``TextGenerator`` contract on an
injected network. DI per plan §3.8: the caller (composition root /
serving wiring) owns checkpoint loading and the device decision -- the
faz11-12 plan's D-E rule (CPU while a training task is alive, CUDA when
idle) is a SERVING policy and lives there, not here.

Determinism: sampling draws from a private CPU ``torch.Generator``
seeded from ``SamplingSpec.seed``, and the logits are moved to CPU
float32 before filtering -- the same (net weights, prompt, spec) triple
reproduces the same output ids on any device.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from evolutionai.core.interfaces.inference import SamplingSpec, TextGenerator


def _banned_ngram_completions(
    ids: Sequence[int], n: int,
) -> set[int]:
    """Token ids that would complete an already-seen n-gram.

    Standard no-repeat-ngram rule: if the trailing ``n - 1`` tokens
    match an earlier ``n - 1``-gram, the token that followed it back
    then is banned now.
    """
    if n <= 0 or len(ids) + 1 < n:
        return set()
    prefix = tuple(ids[len(ids) - (n - 1):]) if n > 1 else ()
    banned: set[int] = set()
    for i in range(len(ids) - n + 1):
        if tuple(ids[i:i + n - 1]) == prefix:
            banned.add(int(ids[i + n - 1]))
    return banned


def _apply_repetition_penalty(
    logits: torch.Tensor, ids: Sequence[int], penalty: float,
) -> torch.Tensor:
    """Soft down-weight of already-seen tokens (Keskar et al. 2019).

    Each token id already present in ``ids`` has its logit divided by
    ``penalty`` when positive and multiplied when negative, so a value
    above 1.0 uniformly discourages repeating it -- once per unique
    token, NOT scaled by how often it appeared. ``penalty == 1.0`` is a
    no-op. Complements the hard ``no_repeat_ngram`` ban: this catches the
    frequent-token over-use (small/early models looping on "en buyuk ...
    en buyuk") that never forms an exact banned n-gram.
    """
    if penalty == 1.0 or not ids:
        return logits
    idx = torch.tensor(sorted({int(i) for i in ids}), dtype=torch.long)
    vals = logits[idx]
    logits[idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def _apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.numel():
        return logits
    kth = torch.topk(logits, top_k).values[-1]
    return logits.masked_fill(logits < kth, float("-inf"))


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    # Keep the smallest prefix whose mass reaches top_p; the top token
    # always survives (shift the cutoff by one).
    cut = cumprobs > top_p
    cut[1:] = cut[:-1].clone()
    cut[0] = False
    banned_ids = sorted_idx[cut]
    return logits.index_fill(0, banned_ids, float("-inf"))


class SamplingGenerator(TextGenerator):
    """Autoregressive sampler over an injected causal LM.

    Args:
        net: the language model; ``net(tokens)`` returns logits of
            shape ``(batch, seq, vocab)``.
        max_seq_len: context window; longer histories are cropped to
            the trailing window before each forward.
        device: where the forward runs (the injected net must already
            live there).
        eos_id: optional end-of-sequence token id; generation stops
            early when it is produced (the eos itself is returned).
    """

    def __init__(
        self,
        *,
        net: torch.nn.Module,
        max_seq_len: int,
        device: str = "cpu",
        eos_id: int | None = None,
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        self._net = net
        self._max_seq_len = int(max_seq_len)
        self._device = str(device)
        self._eos_id = eos_id

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        spec: SamplingSpec | None = None,
    ) -> list[int]:
        spec = spec if spec is not None else SamplingSpec()
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError(
                "SamplingGenerator.generate: prompt_ids must not be empty"
            )
        rng = torch.Generator(device="cpu").manual_seed(int(spec.seed))
        was_training = self._net.training
        self._net.eval()
        out: list[int] = []
        try:
            for _ in range(int(spec.max_new_tokens)):
                ctx = ids[-self._max_seq_len:]
                tokens = torch.tensor(
                    [ctx], dtype=torch.long, device=self._device,
                )
                logits = self._net(tokens)[0, -1].detach().float().cpu()
                logits = _apply_repetition_penalty(
                    logits, ids, float(spec.repetition_penalty),
                )
                banned = _banned_ngram_completions(
                    ids, int(spec.no_repeat_ngram),
                )
                # Ban only when something survives -- a fully-banned
                # vocabulary would turn softmax into NaN; repeating is
                # the lesser failure.
                if banned and len(banned) < logits.numel():
                    logits[list(banned)] = float("-inf")
                if spec.temperature <= 0:
                    next_id = int(torch.argmax(logits).item())
                else:
                    logits = logits / float(spec.temperature)
                    logits = _apply_top_k(logits, int(spec.top_k))
                    logits = _apply_top_p(logits, float(spec.top_p))
                    probs = torch.softmax(logits, dim=-1)
                    next_id = int(
                        torch.multinomial(
                            probs, num_samples=1, generator=rng,
                        ).item()
                    )
                ids.append(next_id)
                out.append(next_id)
                if self._eos_id is not None and next_id == self._eos_id:
                    break
        finally:
            if was_training:
                self._net.train()
        return out
