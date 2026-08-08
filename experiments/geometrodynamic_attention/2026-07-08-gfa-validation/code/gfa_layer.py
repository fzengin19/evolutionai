import math
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class GeometrodynamicFieldAttention(nn.Module):
    """Geometrodynamic Field Attention (GFA) layer with Split Q/K, Learnable Scales, and Relative Bias.
    
    Replaces dot-product self-attention with wave-interference patterns
    on a bounded latent manifold space.
    """
    def __init__(
        self, 
        dim: int, 
        num_heads: int, 
        head_dim: int, 
        spatial_dim: int, 
        eps: float = 1e-5, 
        use_checkpoint: bool = False,
        shared_geometry: bool = False,
        max_len: int = 8192
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.spatial_dim = spatial_dim
        self.eps = eps
        self.use_checkpoint = use_checkpoint
        self.shared_geometry = shared_geometry
        self.max_len = max_len
        
        # Learnable logit scale per head (replaces /sqrt(head_dim) divider)
        self.logit_scale = nn.Parameter(torch.ones(num_heads))
        
        # Relative Position Bias Embedding
        self.rel_pos_bias = nn.Embedding(2 * max_len, num_heads)
        
        # Manifold projections
        self.coord_q_proj = nn.Linear(dim, num_heads * spatial_dim, bias=False)
        self.amp_q_proj = nn.Linear(dim, num_heads, bias=False)
        self.phase_q_proj = nn.Linear(dim, num_heads)
        
        if self.shared_geometry:
            self.coord_k_proj = self.coord_q_proj
            self.amp_k_proj = self.amp_q_proj
            self.phase_k_proj = self.phase_q_proj
        else:
            self.coord_k_proj = nn.Linear(dim, num_heads * spatial_dim, bias=False)
            self.amp_k_proj = nn.Linear(dim, num_heads, bias=False)
            self.phase_k_proj = nn.Linear(dim, num_heads)
            
        self.freq_proj = nn.Linear(dim, num_heads)
        self.v_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        
        # Track metrics for validation analysis
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize phase weights/bias to break symmetry
        nn.init.uniform_(self.phase_q_proj.bias, -1.0, 1.0)
        nn.init.uniform_(self.phase_q_proj.weight, -0.02, 0.02)
        if not self.shared_geometry:
            nn.init.uniform_(self.phase_k_proj.bias, -1.0, 1.0)
            nn.init.uniform_(self.phase_k_proj.weight, -0.02, 0.02)
            
        # Initialize frequencies to small positive values (softplus will map them)
        nn.init.uniform_(self.freq_proj.weight, 0.01, 0.1)
        nn.init.constant_(self.freq_proj.bias, 0.1)
        # Initialize logit scale parameters to 1.0
        nn.init.constant_(self.logit_scale, 1.0)
        # Initialize relative bias to zero
        nn.init.constant_(self.rel_pos_bias.weight, 0.0)

    def _attend(
        self, 
        P_q: torch.Tensor, 
        P_k: torch.Tensor,
        A_q: torch.Tensor, 
        A_k: torch.Tensor,
        Phi_q: torch.Tensor, 
        Phi_k: torch.Tensor,
        Omega: torch.Tensor, 
        V: torch.Tensor, 
        is_causal: bool = True
    ) -> torch.Tensor:
        # Cast to float32 for numerical stability of trigonometric & sqrt operations
        P_q_32 = P_q.float()
        P_k_32 = P_k.float()
        A_q_32 = A_q.float()
        A_k_32 = A_k.float()
        Phi_q_32 = Phi_q.float()
        Phi_k_32 = Phi_k.float()
        Omega_32 = Omega.float()
        V_32 = V.float()
        
        B, H, L, S = P_q_32.shape
        
        # 1. Pairwise distance in S-dim space (expansion method to save memory)
        P_q_sq = torch.sum(P_q_32 ** 2, dim=-1, keepdim=True)  # [B, H, L, 1]
        P_k_sq = torch.sum(P_k_32 ** 2, dim=-1, keepdim=True)  # [B, H, L, 1]
        dist_sq = P_q_sq + P_k_sq.transpose(-2, -1) - 2 * torch.matmul(P_q_32, P_k_32.transpose(-2, -1))
        
        # Stability Guard: avoid sqrt(0) gradients and negative float precision issues
        dist = torch.sqrt(torch.clamp(dist_sq, min=0.0) + self.eps)
        dist_norm = dist / math.sqrt(self.spatial_dim)
        
        # 2. Wave interference calculation with key-frequency: 
        # cos(Omega_k * dist + (Phi_q - Phi_k))
        Omega_k = Omega_32.transpose(-2, -1)
        phase_diff = Phi_q_32 - Phi_k_32.transpose(-2, -1)
        interference = torch.cos(Omega_k * dist_norm + phase_diff)
        
        # 3. Amplitude Matrix multiplication
        amp_matrix = torch.matmul(A_q_32, A_k_32.transpose(-2, -1))
        
        # 4. Field affinity matrix scaled by learnable head logit scale
        scale = torch.nn.functional.softplus(self.logit_scale).view(1, H, 1, 1)
        affinity = (amp_matrix * interference) * scale
        
        # 5. Add Relative Position Bias
        q_idx = torch.arange(L, device=V_32.device).unsqueeze(1) # [L, 1]
        k_idx = torch.arange(L, device=V_32.device).unsqueeze(0) # [1, L]
        rel_dist = q_idx - k_idx # [L, L]
        rel_idx = rel_dist + self.max_len # [L, L]
        rel_bias = self.rel_pos_bias(rel_idx) # [L, L, H]
        rel_bias = rel_bias.permute(2, 0, 1).unsqueeze(0) # [1, H, L, L]
        
        affinity = affinity + rel_bias
        
        # Autoregressive causal mask
        if is_causal:
            mask = torch.triu(
                torch.full((L, L), float('-inf'), device=V_32.device, dtype=V_32.dtype), 
                diagonal=1
            )
            affinity = affinity + mask
            
        weights = torch.softmax(affinity, dim=-1)
        self.last_weights = weights # Cache weights for target retrieval metrics
        
        # Calculate attention entropy and max weight for metrics reporting
        with torch.no_grad():
            entropy_tensor = -torch.sum(weights * torch.log(weights + 1e-9), dim=-1)
            self.last_entropy = entropy_tensor.mean().item()
            # Measure max weight strictly at the final query index (bypasses L=0 causal mask artifact)
            self.last_max_weight = weights[:, :, -1, :].max().item()
            
        out = torch.matmul(weights, V_32)
        
        # Cast back to original input dtype
        return out.to(dtype=P_q.dtype)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, L, E = x.shape
        H = self.num_heads
        S = self.spatial_dim
        D_h = self.head_dim
        
        # Projections
        P_q = torch.tanh(self.coord_q_proj(x).view(B, L, H, S).transpose(1, 2))
        P_k = torch.tanh(self.coord_k_proj(x).view(B, L, H, S).transpose(1, 2))
        
        # Amplitudes
        raw_amp_q = self.amp_q_proj(x).view(B, L, H, 1).transpose(1, 2)
        raw_amp_k = self.amp_k_proj(x).view(B, L, H, 1).transpose(1, 2)
        A_q = torch.nn.functional.softplus(raw_amp_q) + 1e-6
        A_k = torch.nn.functional.softplus(raw_amp_k) + 1e-6
        # RMS Normalization over heads
        A_q = A_q / torch.sqrt(torch.mean(A_q ** 2, dim=1, keepdim=True) + self.eps)
        A_k = A_k / torch.sqrt(torch.mean(A_k ** 2, dim=1, keepdim=True) + self.eps)
        
        # Phases
        Phi_q = torch.tanh(self.phase_q_proj(x).view(B, L, H, 1).transpose(1, 2)) * math.pi
        Phi_k = torch.tanh(self.phase_k_proj(x).view(B, L, H, 1).transpose(1, 2)) * math.pi
        
        # Frequency
        Omega = torch.nn.functional.softplus(self.freq_proj(x).view(B, L, H, 1).transpose(1, 2))
        
        # Value projection
        V = self.v_proj(x).view(B, L, H, D_h).transpose(1, 2)
        
        # Run attention (with optional activation checkpointing)
        if self.use_checkpoint and self.training:
            attn_out = checkpoint(self._attend, P_q, P_k, A_q, A_k, Phi_q, Phi_k, Omega, V, is_causal, use_reentrant=False)
        else:
            attn_out = self._attend(P_q, P_k, A_q, A_k, Phi_q, Phi_k, Omega, V, is_causal)
            
        # Reshape and project output back to E
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, H * D_h)
        return self.out_proj(attn_out)
