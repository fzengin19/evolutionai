import torch
import torch.nn as nn

class BilinearLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.w1 = nn.Linear(in_dim, out_dim, bias=False)
        self.w2 = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = (W1 x) * (W2 x)
        return self.w1(x) * self.w2(x)


class GatedResidualLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, dim)
        self.w_val = nn.Linear(dim, dim)
        self.last_gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate = sigmoid(W_gate x)
        gate = torch.sigmoid(self.w_gate(x))
        # Cache for telemetry tracking
        self.last_gate = gate.detach()
        val = self.w_val(x)
        return x + gate * val


class TelemetryModel(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 32, out_dim: int = 2):
        super().__init__()
        self.linear = nn.Linear(in_dim, hidden_dim)
        self.bilinear = BilinearLayer(hidden_dim, hidden_dim)
        self.gated_residual = GatedResidualLayer(hidden_dim)
        self.output = nn.Linear(hidden_dim, out_dim)
        
        # Dictionary to store intermediate activations during forward pass
        self.act_cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.linear(x)
        self.act_cache['linear'] = h1.detach()
        
        h2 = self.bilinear(h1)
        self.act_cache['bilinear'] = h2.detach()
        
        h3 = self.gated_residual(h2)
        self.act_cache['gated_residual'] = h3.detach()
        
        out = self.output(h3)
        self.act_cache['output'] = out.detach()
        
        return out
