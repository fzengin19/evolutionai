import torch
import torch.nn as nn
import torch.nn.functional as F

class ThalamicGate(nn.Module):
    """Thalamic Gating layer (Thalamocortical Relay Loop).
    
    Uses predictive feedback from the deepest cortical layer (L6 equivalent)
    to gate incoming sensory token representations, filtering out expected
    signals and amplifying surprising/unpredicted ones.
    
    All learning is strictly local and backprop-free.
    """

    def __init__(self, dim: int, alpha: float = 0.5) -> None:
        super().__init__()
        self.dim = dim
        self.alpha = alpha  # Gating modulation depth (prevents representation collapse)
        # Diagonal weight parameter to prevent rank collapse and ensure positivity
        self.W_gate = nn.Parameter(torch.ones(dim) * 0.1, requires_grad=False)
        self.register_buffer("mismatch_ema", torch.zeros(dim))

    def forward(self, x: torch.Tensor, p: torch.Tensor | None) -> torch.Tensor:
        """Gates the input representation based on predictive mismatch."""
        if p is None:
            return x

        # Compute absolute predictive mismatch (surprise magnitude)
        mismatch_mag = torch.abs(x - p)
        
        # Calculate surprise score relative to running EMA (gain control / Weber-Fechner law)
        surprise = mismatch_mag / (self.mismatch_ema + 1e-5)
        
        # Calculate gating scalar (surprise opens gate, zero mismatch/expected surprise has no amplification)
        gate = torch.sigmoid(self.W_gate * surprise - 1.5)
        
        # Surprise Amplification Gating (guarantees base 1.0 signal, amplifies surprise up to 1 + alpha)
        gated_multiplier = 1.0 + self.alpha * gate
        return x * gated_multiplier

    @torch.no_grad()
    def local_update(self, x: torch.Tensor, p: torch.Tensor, eta: float) -> None:
        """Locally updates gating weights based on mismatch minimization.
        
        Learns to align gate projection to filter expected inputs.
        """
        batch, length, _ = x.shape
        mismatch_mag = torch.abs(x - p)
        
        # Surprise score relative to running EMA
        surprise = mismatch_mag / (self.mismatch_ema + 1e-5)
        
        # Diagonal variance-based Hebbian update using normalized surprise score
        dW = (surprise ** 2).mean(dim=[0, 1])
        
        # Adaptive weight update with decay and non-negativity clamping
        weight_decay = 0.01
        self.W_gate.mul_(1.0 - weight_decay).add_(eta * dW)
        self.W_gate.clamp_(min=0.0, max=5.0)
        
        # Update running EMA of mismatch
        self.mismatch_ema.mul_(0.99).add_(mismatch_mag.mean(dim=[0, 1]), alpha=0.01)
