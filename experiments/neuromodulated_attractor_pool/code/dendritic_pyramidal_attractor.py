import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def soft_k_wta(x: torch.Tensor, k: int, temperature: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Soft-WTA (Parvalbumin-like local competition).
    
    Gradually suppresses activations below the top-k threshold, preserving
    sub-threshold gradients for learning.
    """
    shape = x.shape
    x_flat = x.view(-1, shape[-1])
    kth_val, _ = torch.topk(x_flat.abs(), k, dim=-1, sorted=True)
    threshold = kth_val[:, -1:]
    soft_mask = torch.sigmoid((x_flat.abs() - threshold) / temperature)
    out = (x_flat * soft_mask).view(shape)
    return out, threshold.view(shape[:-1] + (1,))

class DendriticPyramidalAttractor(nn.Module):
    """Biologically realistic compartmental Pyramidal neuron pool (Basal, Apical, Soma, Ca-Spikes).
    
    Features additive dendritic compartment integration, soft competitive lateral inhibition,
    and selection-frequency based BCM threshold tracking to prevent representation collapse
    without backpropagation.
    """

    def __init__(self, dim: int, pool_dim: int, chunk: int, k: int = 16, alpha: float = 0.5, gamma: float = 2.0) -> None:
        super().__init__()
        self.pool_dim = int(pool_dim)
        self.chunk = int(chunk)
        self.k = k
        self.alpha = alpha  # Dendritic coupling scale
        self.gamma = gamma  # Calcium spike coupling scale

        # Top-down predictive feedback GRU (Requires no grad, backprop-free)
        self.slow_gru = nn.GRU(pool_dim, pool_dim, batch_first=True)
        for param in self.slow_gru.parameters():
            param.requires_grad = False

        # Somatic readout projection (Trained via standard BP)
        self.out_proj = nn.Linear(pool_dim, dim)
        self.predict_next = nn.Linear(pool_dim, pool_dim)

        # Compartmental Pyramidal Weights (Zero-BP, updated locally)
        self.W_basal = nn.Parameter(torch.randn(pool_dim, dim) * 0.02, requires_grad=False)
        self.W_apical = nn.Parameter(torch.randn(pool_dim, pool_dim) * 0.02, requires_grad=False)

        # Homeostatic buffers
        self.register_buffer("firing_rate_ema", torch.zeros(pool_dim))
        self.register_buffer("theta_BCM", torch.ones(pool_dim) * 0.1)
        self.register_buffer("activation_bias", torch.zeros(pool_dim))
        
        # Local coincidence registers
        self.register_buffer("coincidence_apical", torch.zeros(pool_dim, pool_dim))
        self.register_buffer("coincidence_basal", torch.zeros(pool_dim, dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape

        # 1. Basal Compartment Potential (Feedforward Sensory Drive)
        V_basal = F.linear(x, self.W_basal) + self.activation_bias
        V_basal_sparse, threshold = soft_k_wta(V_basal, self.k, temperature=0.05)

        # 2. Recurrent Context Processing (Apical pathway drive)
        pad = (-length) % self.chunk
        if pad:
            drive_padded = F.pad(V_basal_sparse, (0, 0, 0, pad))
        else:
            drive_padded = V_basal_sparse

        chunks = drive_padded.view(batch, -1, self.chunk, self.pool_dim).mean(dim=2)
        slow, _ = self.slow_gru(chunks)

        # Causal Chunk Shifting: Prevents causal future-leak
        slow_causal = F.pad(slow[:, :-1], (0, 0, 1, 0))

        # 3. Apical Compartment Potential (Top-Down Predictive Feedback)
        # Compute projection at chunk-level first (8x fewer FLOPs)
        V_apical_chunk = F.linear(slow_causal, self.W_apical)
        V_apical = V_apical_chunk.unsqueeze(2).expand(-1, -1, self.chunk, -1).reshape(batch, -1, self.pool_dim)[:, :length]

        # 4. Local Calcium Spike Detection (BAC coincidence between basal and apical)
        Ca = torch.sigmoid(V_apical) * torch.tanh(V_basal_sparse)

        # 5. Somatic Integration (Additive compartmental current injection)
        V_soma = V_basal_sparse + self.alpha * Ca
        H = torch.tanh(V_soma)

        # Output projection (Trained via standard BP)
        residual = self.out_proj(H)

        # 6. Local Coincidence Gating (Only updated during training)
        if self.training:
            with torch.no_grad():
                # Apical association trace (Sum Ca over chunks first to do chunk-level matmul, 8x fewer FLOPs)
                pad_val = (-length) % self.chunk
                if pad_val:
                    Ca_padded = F.pad(Ca, (0, 0, 0, pad_val))
                else:
                    Ca_padded = Ca
                Ca_chunk = Ca_padded.view(batch, -1, self.chunk, self.pool_dim).sum(dim=2)
                coinc_apical = torch.matmul(Ca_chunk.transpose(1, 2), slow_causal) / length
                self.coincidence_apical.mul_(0.95).add_(coinc_apical.mean(dim=0), alpha=0.05)

                # Basal association trace with standard BCM sliding threshold (direct scaling)
                H_mod = H * (H - self.theta_BCM)
                coinc_basal = torch.matmul(H_mod.transpose(1, 2), x) / length
                self.coincidence_basal.mul_(0.95).add_(coinc_basal.mean(dim=0), alpha=0.05)

                # Track selection frequency (binary mask using the exact top-k threshold) to prevent bias drift
                active_mask = (V_basal.abs() >= threshold).float().mean(dim=[0, 1])
                self.firing_rate_ema.mul_(0.99).add_(active_mask, alpha=0.01)

                batch_mean_sq = (H**2).mean(dim=[0, 1])
                self.theta_BCM.mul_(0.99).add_(batch_mean_sq, alpha=0.01)

                # Firing rate homeostasis update
                target_rate = self.k / self.pool_dim
                self.activation_bias.add_(0.01 * (target_rate - self.firing_rate_ema))

        if slow.size(1) > 1:
            pred = self.predict_next(slow[:, :-1])
            # Normalize both prediction and targets to keep scale stable and prevent gradient distraction
            normed_pred = F.layer_norm(pred.float(), (self.pool_dim,))
            normed_target = F.layer_norm(chunks[:, 1:].detach().float(), (self.pool_dim,))
            aux = F.mse_loss(normed_pred, normed_target)
        else:
            aux = residual.new_zeros(())

        return residual, aux

    def gate_value(self) -> float:
        return float(self.alpha)
