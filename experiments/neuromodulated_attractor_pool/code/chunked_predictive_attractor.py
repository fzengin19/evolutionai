import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def gate_logit(probability: float) -> float:
    p = min(max(float(probability), 1e-5), 1.0 - 1e-5)
    return math.log(p / (1.0 - p))

def k_wta(x: torch.Tensor, k: int) -> torch.Tensor:
    shape = x.shape
    x_flat = x.view(-1, shape[-1]) # [batch * length, pool_dim]
    val, idx = torch.topk(x_flat.abs(), k, dim=-1)
    mask = torch.zeros_like(x_flat).scatter_(-1, idx, 1.0)
    return (x_flat * mask).view(shape)

class ChunkedPredictiveAttractor(nn.Module):
    """GPU-friendly two-timescale attractor sidecar with k-WTA, BCM homeostasis, and Causal Shifting."""

    def __init__(self, dim: int, pool_dim: int, chunk: int, gate_init: float, k: int = 16) -> None:
        super().__init__()
        self.pool_dim = int(pool_dim)
        self.chunk = int(chunk)
        self.k = k
        self.in_proj = nn.Linear(dim, pool_dim)
        self.slow_gru = nn.GRU(pool_dim, pool_dim, batch_first=True)
        self.out_proj = nn.Linear(2 * pool_dim, dim)
        self.predict_next = nn.Linear(pool_dim, pool_dim)
        self.gate_logit = nn.Parameter(torch.tensor(gate_logit(gate_init)))
        
        # Sparse Hebbian and Homeostatic buffers (GPU-resident)
        self.register_buffer("firing_rate_ema", torch.zeros(pool_dim))
        self.register_buffer("bcm_threshold", torch.ones(pool_dim) * 0.1)
        self.register_buffer("activation_bias", torch.zeros(pool_dim))
        self.register_buffer("coincidence", torch.zeros(pool_dim, pool_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        
        # Apply homeostatic bias and k-WTA lateral inhibition
        drive_logits = self.in_proj(x) + self.activation_bias
        drive = torch.tanh(drive_logits)
        drive_sparse = k_wta(drive, self.k)
        
        pad = (-length) % self.chunk
        if pad:
            drive_padded = F.pad(drive_sparse, (0, 0, 0, pad))
        else:
            drive_padded = drive_sparse
            
        chunks = drive_padded.view(batch, -1, self.chunk, self.pool_dim).mean(dim=2)
        slow, _ = self.slow_gru(chunks)
        
        # CRITICAL BUG FIX: Causal Chunk Shifting (Solves Future Leak)
        # Shift the slow recurrent states along sequence dimension by 1 chunk to enforce causality
        # This guarantees that at token t, the slow recurrent context has zero sight of future tokens.
        slow_causal = F.pad(slow[:, :-1], (0, 0, 1, 0))
        
        # Zero-Copy Token Expansion
        slow_token = slow_causal.unsqueeze(2).expand(-1, -1, self.chunk, -1).reshape(batch, -1, self.pool_dim)[:, :length]
        
        # Output projection
        residual = self.out_proj(torch.cat([drive_sparse, slow_token], dim=-1))
        
        # Conditional Coincidence execution (Skip during eval() to save GPU bandwidth)
        if self.training:
            with torch.no_grad():
                coincidence = torch.matmul(drive_sparse.transpose(1, 2), slow_token) / length
                # Exponential moving average of coincidence trace
                self.coincidence.mul_(0.95).add_(coincidence.mean(dim=0), alpha=0.05)
                
                # Update homeostasis EMAs
                batch_mean = drive_sparse.abs().mean(dim=[0, 1])
                self.firing_rate_ema.mul_(0.99).add_(batch_mean, alpha=0.01)
                
                batch_mean_sq = (drive_sparse**2).mean(dim=[0, 1])
                self.bcm_threshold.mul_(0.99).add_(batch_mean_sq, alpha=0.01)
                
                # Firing rate homeostasis update
                target_rate = self.k / self.pool_dim
                self.activation_bias.add_(0.01 * (target_rate - self.firing_rate_ema))
                
        if slow.size(1) > 1:
            pred = self.predict_next(slow[:, :-1])
            aux = F.mse_loss(pred.float(), chunks[:, 1:].detach().float())
        else:
            aux = residual.new_zeros(())
            
        gate = torch.sigmoid(self.gate_logit)
        return gate * residual, aux

    def gate_value(self) -> float:
        return float(torch.sigmoid(self.gate_logit.detach()).item())
