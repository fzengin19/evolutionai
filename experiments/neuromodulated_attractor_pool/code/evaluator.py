import torch
import torch.nn.functional as F
import numpy as np
import contextlib
from .run_config import RunConfig
from .tiny_decoder_lm import TinyDecoderLM
from .real_corpus import RealCorpus

VOCAB = 26112
AMP_DTYPE = torch.bfloat16

class Evaluator:
    """Handles model evaluation and continuation token corruption logic."""
    
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def autocast_context(device: torch.device):
        if device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=AMP_DTYPE)
        return contextlib.nullcontext()

    @staticmethod
    def ce_loss(logits: torch.Tensor, y: torch.Tensor, *, start: int = 0) -> torch.Tensor:
        logits = logits[:, start:].contiguous()
        y = y[:, start:].contiguous()
        return F.cross_entropy(logits.view(-1, VOCAB).float(), y.view(-1))

    def tail_start(self) -> int:
        return max(1, min(self.cfg.seq_len - 1, int(round(self.cfg.seq_len * self.cfg.prefix_fraction))))

    def corrupt_tail_tokens(self, x: torch.Tensor, *, seed: int) -> torch.Tensor:
        if self.cfg.tail_noise_prob <= 0:
            return x
        start = self.tail_start()
        if start >= x.size(1):
            return x
        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(seed))
        out = x.clone()
        tail = out[:, start:]
        mask = torch.rand(tail.shape, device=x.device, generator=generator) < self.cfg.tail_noise_prob
        noise = torch.randint(0, VOCAB, tail.shape, device=x.device, generator=generator).to(tail.dtype)
        out[:, start:] = torch.where(mask, noise, tail)
        return out

    @torch.no_grad()
    def evaluate(
        self,
        model: TinyDecoderLM,
        corpus: RealCorpus,
        plan: np.ndarray,
        device: torch.device,
        *,
        seed_base: int,
    ) -> dict:
        model.eval()
        clean_full_accum = torch.zeros(1, device=device)
        clean_tail_accum = torch.zeros(1, device=device)
        noisy_full_accum = torch.zeros(1, device=device)
        noisy_tail_accum = torch.zeros(1, device=device)
        aux_accum = torch.zeros(1, device=device)
        start = self.tail_start()
        for idx, starts in enumerate(plan):
            x, y = corpus.batch(starts, device)
            with self.autocast_context(device):
                logits, aux = model(x)
                full = self.ce_loss(logits, y)
                tail = self.ce_loss(logits, y, start=start)
                noisy_x = self.corrupt_tail_tokens(x, seed=seed_base + idx)
                noisy_logits, _ = model(noisy_x)
                noisy_full = self.ce_loss(noisy_logits, y)
                noisy_tail = self.ce_loss(noisy_logits, y, start=start)
            clean_full_accum.add_(full.detach())
            clean_tail_accum.add_(tail.detach())
            noisy_full_accum.add_(noisy_full.detach())
            noisy_tail_accum.add_(noisy_tail.detach())
            aux_accum.add_(aux.detach())
        n = max(1, len(plan))
        model.train()
        return {
            "clean_val_loss": float(clean_full_accum.item() / n),
            "clean_tail_loss": float(clean_tail_accum.item() / n),
            "noisy_val_loss": float(noisy_full_accum.item() / n),
            "noisy_tail_loss": float(noisy_tail_accum.item() / n),
            "aux_loss": float(aux_accum.item() / n),
        }
