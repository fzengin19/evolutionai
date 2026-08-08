import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .run_config import RunConfig
from .tiny_decoder_lm import TinyDecoderLM
from .real_corpus import RealCorpus
from .running_stats import RunningStats
from .evaluator import Evaluator
from .dendritic_pyramidal_attractor import soft_k_wta

ATTRACTOR_ARMS = {"attractor_pure_local", "attractor_vectorized"}

class Trainer:
    """Orchestrates the training process of the CPN model using Zero-BP local rules."""

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.evaluator = Evaluator(cfg)

    @staticmethod
    def is_attractor_arm(arm: str) -> bool:
        return arm in ATTRACTOR_ARMS

    def lr_at(self, step: int) -> float:
        if step < self.cfg.warmup:
            return self.cfg.lr * float(step + 1) / max(1, self.cfg.warmup)
        progress = (step - self.cfg.warmup) / max(1, self.cfg.steps - self.cfg.warmup)
        return 0.1 * self.cfg.lr + 0.5 * (self.cfg.lr - 0.1 * self.cfg.lr) * (1.0 + math.cos(math.pi * progress))

    def copy_shared_weights(self, dst: nn.Module, ref_state: dict[str, torch.Tensor]) -> None:
        state = dst.state_dict()
        for name, tensor in ref_state.items():
            if "attractor" in name or "thalamic_gate" in name or "feedback_proj" in name:
                continue
            if name in state and state[name].shape == tensor.shape:
                state[name].copy_(tensor)

    def count_params(self, model: nn.Module) -> int:
        seen = set()
        total = 0
        for param in model.parameters():
            if id(param) not in seen:
                total += param.numel()
                seen.add(id(param))
        return total

    @staticmethod
    def _normalize_trace(trace: torch.Tensor) -> torch.Tensor:
        """L2-normalize coincidence trace to prevent explosive updates."""
        norm = trace.norm() + 1e-8
        return trace / norm

    def _update_pure_local(self, model: TinyDecoderLM, M: float, eta: float, x_embed: torch.Tensor, p_feed: torch.Tensor | None) -> None:
        """Applies local 3-factor Hebbian learning and Synaptic Scaling to all CPN layers."""
        with torch.no_grad():
            for block in model.blocks:
                att = block.attractor
                if att is None:
                    continue

                # 1. Update Basal Weights
                normed_b = self._normalize_trace(att.coincidence_basal)
                dW_b = eta * M * normed_b
                att.W_basal.add_(dW_b)
                
                # Basal Synaptic Scaling (Row-wise L2 norm normalization to radius 0.02 * sqrt(dim))
                dim = att.W_basal.shape[1]
                target_norm_b = 0.02 * math.sqrt(dim)
                norms_b = att.W_basal.norm(dim=1, keepdim=True) + 1e-8
                att.W_basal.div_(norms_b).mul_(target_norm_b)

                # 2. Update Apical Weights
                normed_a = self._normalize_trace(att.coincidence_apical)
                dW_a = eta * M * normed_a
                att.W_apical.add_(dW_a)
                
                # Apical Synaptic Scaling (Row-wise L2 norm normalization to radius 0.02 * sqrt(pool_dim))
                pool_dim = att.W_apical.shape[1]
                target_norm_a = 0.02 * math.sqrt(pool_dim)
                norms_a = att.W_apical.norm(dim=1, keepdim=True) + 1e-8
                att.W_apical.div_(norms_a).mul_(target_norm_a)

            # 3. Update Thalamic Gate and Feedback Projection
            if model.thalamic_gate is not None and p_feed is not None:
                model.thalamic_gate.local_update(x_embed, p_feed, eta)
                
                # Local Hebbian projection learning for L6 feedback prediction
                last_att = model.blocks[-1].attractor
                if last_att is not None:
                    # Get causal context
                    batch, length, _ = x_embed.shape
                    V_basal = F.linear(x_embed, last_att.W_basal) + last_att.activation_bias
                    V_basal_sparse, _ = soft_k_wta(V_basal, last_att.k, temperature=0.05)
                    
                    pad = (-length) % last_att.chunk
                    drive_padded = F.pad(V_basal_sparse, (0, 0, 0, pad)) if pad else V_basal_sparse
                    chunks = drive_padded.view(batch, -1, last_att.chunk, last_att.pool_dim).mean(dim=2)
                    slow, _ = last_att.slow_gru(chunks)
                    slow_causal = F.pad(slow[:, :-1], (0, 0, 1, 0))
                    
                    # Expand slow context to token-level
                    slow_token = slow_causal.unsqueeze(2).expand(-1, -1, last_att.chunk, -1).reshape(batch, -1, last_att.pool_dim)[:, :length]
                    
                    # Learn mapping from slow context to embed representation (averaged across batch)
                    dW_proj = torch.matmul(x_embed.transpose(1, 2), slow_token).mean(dim=0) / length
                    model.feedback_proj.weight.add_(eta * dW_proj)
                    
                    # Row-wise Synaptic Scaling for feedback_proj
                    norms_proj = model.feedback_proj.weight.norm(dim=1, keepdim=True) + 1e-8
                    model.feedback_proj.weight.div_(norms_proj).mul_(0.02 * math.sqrt(model.feedback_proj.weight.shape[1]))

    def _perturb_vectorized(self, model: TinyDecoderLM, F_ref: float, noise_factor: float, device: torch.device):
        """Stances and perturbs all layers vectorized using Weber's Law (synapse-level noise scale)."""
        attractors = [b.attractor for b in model.blocks if b.attractor is not None]
        n = len(attractors)
        if n == 0:
            return None

        W_b_stack = torch.stack([a.W_basal.detach().clone() for a in attractors])
        W_a_stack = torch.stack([a.W_apical.detach().clone() for a in attractors])

        # Weber's Law: synaptic noise is inversely related to synapse strength
        # Weak weights fluctuate highly, strong ones are protected and stable.
        b_noise_scale = 0.005 * noise_factor / (W_b_stack.abs() + 0.05)
        noise_b = torch.randn_like(W_b_stack) * b_noise_scale

        a_noise_scale = 0.005 * noise_factor / (W_a_stack.abs() + 0.05)
        noise_a = torch.randn_like(W_a_stack) * a_noise_scale

        perturbed_b = W_b_stack + noise_b
        perturbed_a = W_a_stack + noise_a
        for i, att in enumerate(attractors):
            att.W_basal.copy_(perturbed_b[i])
            att.W_apical.copy_(perturbed_a[i])

        return W_b_stack, W_a_stack, noise_b, noise_a

    def _update_vectorized(self, model: TinyDecoderLM, W_b_orig, W_a_orig, noise_b, noise_a, M: float, eta: float) -> None:
        """Applies vectorized updates and row-wise Synaptic Scaling to all layers in one operation."""
        with torch.no_grad():
            attractors = [b.attractor for b in model.blocks if b.attractor is not None]
            if len(attractors) == 0:
                return

            gate_b = torch.stack([a.coincidence_basal.abs() for a in attractors])
            gate_a = torch.stack([a.coincidence_apical.abs() for a in attractors])

            dW_b = eta * M * (noise_b * gate_b)
            dW_a = eta * M * (noise_a * gate_a)
            W_b_new = W_b_orig + dW_b
            W_a_new = W_a_orig + dW_a

            # Synaptic Scaling: Row-wise L2 norm normalization (vectorized)
            dim = W_b_stack_shape = W_b_new.shape[-1]
            target_norm_b = 0.02 * math.sqrt(dim)
            norms_b = W_b_new.norm(dim=2, keepdim=True) + 1e-8
            W_b_new.div_(norms_b).mul_(target_norm_b)

            pool_dim = W_a_new.shape[-1]
            target_norm_a = 0.02 * math.sqrt(pool_dim)
            norms_a = W_a_new.norm(dim=2, keepdim=True) + 1e-8
            W_a_new.div_(norms_a).mul_(target_norm_a)

            for i, att in enumerate(attractors):
                att.W_basal.copy_(W_b_new[i])
                att.W_apical.copy_(W_a_new[i])

    def train(
        self,
        arm: str,
        seed: int,
        train_corpus: RealCorpus,
        val_corpus: RealCorpus,
        train_plan: np.ndarray,
        val_plan: np.ndarray,
        ref_state: dict[str, torch.Tensor],
        device: torch.device,
    ) -> dict:
        torch.manual_seed(seed)
        is_att = self.is_attractor_arm(arm)
        model = TinyDecoderLM(self.cfg, arm, self.cfg.ffn_hidden).to(device)
        self.copy_shared_weights(model, ref_state)
        model.train()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stats = RunningStats(beta=0.95) if is_att else None
        t_eval_start = time.perf_counter()
        initial_metrics = self.evaluator.evaluate(model, val_corpus, val_plan, device, seed_base=seed + 30_000)
        eval_time = time.perf_counter() - t_eval_start
        eval_curve = [(0, initial_metrics)]
        train_losses = []
        t0 = time.perf_counter()

        for step, starts in enumerate(train_plan[: self.cfg.steps], start=1):
            for group in optimizer.param_groups:
                group["lr"] = self.lr_at(step - 1)
            optimizer.zero_grad(set_to_none=True)

            vec_state = None
            if arm == "attractor_vectorized":
                F_ref = stats.mean if stats.mean is not None else (train_losses[-1] if train_losses else 8.0)
                vec_state = self._perturb_vectorized(model, F_ref, stats.noise_scale_factor, device)

            # Accumulate activations/embeddings for the local update loop
            x_embed_batch = []
            p_feed_batch = []

            micro_losses = []
            for offset in range(0, self.cfg.batch, self.cfg.micro_batch):
                x, y = train_corpus.batch(starts[offset : offset + self.cfg.micro_batch], device)
                x = self.evaluator.corrupt_tail_tokens(x, seed=seed * 1_000_000 + step * 100 + offset)
                scale = x.shape[0] / self.cfg.batch
                
                # Fetch raw embedding for local gate update tracking
                if is_att:
                    with torch.no_grad():
                        x_embed = model.embed(x)
                        x_embed_batch.append(x_embed)

                with self.evaluator.autocast_context(device):
                    logits, aux = model(x)
                    loss = self.evaluator.ce_loss(logits, y) + self.cfg.aux_weight * aux
                (loss * scale).backward()
                micro_losses.append(loss.detach())

            if self.cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
            optimizer.step()
            train_losses.append(float(torch.stack(micro_losses).mean().item()))

            # ── Post-Forward Attractor Local Update ──
            if is_att:
                F_t = train_losses[-1]
                mean_prev = stats.mean if stats.mean is not None else F_t
                std_prev = stats.var**0.5 if stats.var is not None else 1.0
                is_success = F_t < mean_prev
                stats.update(F_t, is_success)
                
                # Calculate neuromodulator signal
                delta_F = (F_t - mean_prev) / (std_prev + 1e-5)
                M = max(-2.0, min(2.0, -delta_F))
                current_ffn_lr = self.lr_at(step - 1)
                ffn_lr_ratio = current_ffn_lr / self.cfg.lr
                eta = 0.01 * (0.2 + 0.8 * ffn_lr_ratio)

                if arm == "attractor_pure_local":
                    # Collect batch tracking tensors for local updates
                    x_embed_full = torch.cat(x_embed_batch, dim=0)
                    
                    # Extract last block's prediction
                    p_feed_full = None
                    if len(model.blocks) > 0 and model.blocks[-1].attractor is not None:
                        # Re-calculate prediction trace at batch level
                        last_att = model.blocks[-1].attractor
                        with torch.no_grad():
                            V_basal = F.linear(x_embed_full, last_att.W_basal) + last_att.activation_bias
                            V_basal_sparse, _ = soft_k_wta(V_basal, last_att.k, temperature=0.05)
                            
                            batch_size, length, _ = x_embed_full.shape
                            pad = (-length) % last_att.chunk
                            drive_padded = F.pad(V_basal_sparse, (0, 0, 0, pad)) if pad else V_basal_sparse
                            chunks = drive_padded.view(batch_size, -1, last_att.chunk, last_att.pool_dim).mean(dim=2)
                            slow, _ = last_att.slow_gru(chunks)
                            slow_causal = F.pad(slow[:, :-1], (0, 0, 1, 0))
                            
                            p_chunk = model.feedback_proj(slow_causal)
                            p_feed_full = p_chunk.unsqueeze(2).expand(-1, -1, last_att.chunk, -1).reshape(batch_size, -1, self.cfg.dim)[:, :length]
                            
                    self._update_pure_local(model, M, eta, x_embed_full, p_feed_full)
                elif arm == "attractor_vectorized":
                    W_b_orig, W_a_orig, noise_b, noise_a = vec_state
                    self._update_vectorized(model, W_b_orig, W_a_orig, noise_b, noise_a, M, eta)

            # ── Periodic Evaluation ──
            if step % self.cfg.eval_every == 0 or step == self.cfg.steps:
                t_eval_start = time.perf_counter()
                metrics = self.evaluator.evaluate(model, val_corpus, val_plan, device, seed_base=seed + 30_000 + step * 1000)
                eval_time += time.perf_counter() - t_eval_start
                eval_curve.append((step, metrics))
                gate = model.attractor_gate()
                gate_text = "" if gate is None else f" gate={gate:.4f}"
                print(
                    f"  [{arm}/seed{seed}] step {step}/{self.cfg.steps} "
                    f"train {train_losses[-1]:.4f} noisy_tail {metrics['noisy_tail_loss']:.4f} "
                    f"clean_tail {metrics['clean_tail_loss']:.4f}{gate_text}",
                    flush=True,
                )

        wall = (time.perf_counter() - t0) - eval_time
        tokens = self.cfg.steps * self.cfg.batch * self.cfg.seq_len
        peak = float(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0
        final_metrics = eval_curve[-1][1]
        return {
            "arm": arm,
            "seed": int(seed),
            "params": self.count_params(model),
            "ffn_hidden": int(self.cfg.ffn_hidden),
            "initial_noisy_tail_loss": float(eval_curve[0][1]["noisy_tail_loss"]),
            "initial_clean_tail_loss": float(eval_curve[0][1]["clean_tail_loss"]),
            "final_noisy_val_loss": float(final_metrics["noisy_val_loss"]),
            "final_noisy_tail_loss": float(final_metrics["noisy_tail_loss"]),
            "final_clean_val_loss": float(final_metrics["clean_val_loss"]),
            "final_clean_tail_loss": float(final_metrics["clean_tail_loss"]),
            "final_aux_loss": float(final_metrics["aux_loss"]),
            "noisy_tail_loss_drop": float(eval_curve[0][1]["noisy_tail_loss"] - final_metrics["noisy_tail_loss"]),
            "clean_tail_loss_drop": float(eval_curve[0][1]["clean_tail_loss"] - final_metrics["clean_tail_loss"]),
            "mean_train_loss": float(np.mean(train_losses)),
            "tokens_per_sec": float(tokens / max(wall, 1e-9)),
            "wall_sec": float(wall),
            "peak_vram_mb": peak,
            "attractor_gate": model.attractor_gate(),
            "eval_curve": [
                {"step": int(s), **{k: float(v) for k, v in m.items()}}
                for s, m in eval_curve
            ],
        }
