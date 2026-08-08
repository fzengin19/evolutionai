import json
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from model import TelemetryModel

# Ensure results/logs directory exists
output_dir = Path(__file__).resolve().parent.parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# Dataset Generation (Pure PyTorch moons)
def make_moons_pytorch(n_samples=1500, noise=0.15, seed=42):
    torch.manual_seed(seed)
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out
    
    # Outer circle moon
    theta_out = torch.linspace(0, math.pi, n_samples_out)
    x_out = torch.cos(theta_out)
    y_out = torch.sin(theta_out)
    
    # Inner circle moon
    theta_in = torch.linspace(0, math.pi, n_samples_in)
    x_in = 1.0 - torch.cos(theta_in)
    y_in = 0.5 - torch.sin(theta_in)
    
    X = torch.stack([
        torch.cat([x_out, x_in]),
        torch.cat([y_out, y_in])
    ], dim=1)
    
    y = torch.cat([
        torch.zeros(n_samples_out, dtype=torch.long),
        torch.ones(n_samples_in, dtype=torch.long)
    ])
    
    # Add noise
    X = X + torch.randn_like(X) * noise
    return X, y

def train_one_seed(seed):
    print(f"Training seed {seed}...")
    torch.manual_seed(seed)
    
    X_tensor, y_tensor = make_moons_pytorch(n_samples=1500, noise=0.15, seed=seed)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model = TelemetryModel(in_dim=2, hidden_dim=32, out_dim=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Telemetry Tracking Helper
    ema_dict = {}
    beta = 0.99  # EMA coefficient
    
    def update_ema(key, val):
        if key not in ema_dict:
            ema_dict[key] = val
        else:
            ema_dict[key] = beta * ema_dict[key] + (1 - beta) * val
        return ema_dict[key]
        
    def get_layer_grad_norm(layer_name):
        total_norm = 0.0
        for name, param in model.named_parameters():
            if layer_name in name and param.grad is not None:
                total_norm += param.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5
        
    num_epochs = 80
    logs = []
    step_count = 0
    
    for epoch in range(num_epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            
            # Calculate raw telemetry metrics
            step_log = {
                "step": step_count,
                "loss": loss.item()
            }
            
            layers = ['linear', 'bilinear', 'gated_residual', 'output']
            for layer in layers:
                # 1. Activation Norm
                act = model.act_cache.get(layer)
                if act is not None:
                    act_norm = act.norm(2).item()
                    act_mean = act.mean().item()
                else:
                    act_norm, act_mean = 0.0, 0.0
                    
                # 2. Gradient Norm
                grad_norm = get_layer_grad_norm(layer)
                
                # Record Raw values
                step_log[f"{layer}_act_norm"] = act_norm
                step_log[f"{layer}_act_mean"] = act_mean
                step_log[f"{layer}_grad_norm"] = grad_norm
                
                # Record EMA values
                step_log[f"{layer}_act_norm_ema"] = update_ema(f"{layer}_act_norm", act_norm)
                step_log[f"{layer}_act_mean_ema"] = update_ema(f"{layer}_act_mean", act_mean)
                step_log[f"{layer}_grad_norm_ema"] = update_ema(f"{layer}_grad_norm", grad_norm)
                
            # 3. Gate average (specific to gated residual layer)
            gate = model.gated_residual.last_gate
            if gate is not None:
                gate_val = gate.mean().item()
            else:
                gate_val = 0.0
                
            step_log["gated_residual_gate_mean"] = gate_val
            step_log["gated_residual_gate_mean_ema"] = update_ema("gate_mean", gate_val)
            
            logs.append(step_log)
            
            # Optimization step
            optimizer.step()
            step_count += 1
            
    # Save logs to disk per seed
    log_file = output_dir / f"telemetry_log_{seed}.json"
    with log_file.open("w") as fh:
        json.dump(logs, fh, indent=2)

def main():
    seeds = list(range(42, 52)) # 10 seeds
    for seed in seeds:
        train_one_seed(seed)
    print("All training seeds completed successfully.")

if __name__ == "__main__":
    main()
