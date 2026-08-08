import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure paths
code_dir = Path(__file__).resolve().parent
results_dir = code_dir.parent / "results"

# 1. Detrended Cross-Correlation lag analyzer
# Detects correlation of telemetry change rate (t) against future loss slope change rate (t + lag)
def get_best_lag_detrended(signal_values, target_values, max_lag=300, diff_step=10, window=50):
    best_corr = 0.0
    best_lag = 0
    
    sig_arr = np.array(signal_values)
    tar_arr = np.array(target_values)
    
    # Detrending via first difference (clears monotonic soughing artifacts)
    sig_diff = sig_arr[diff_step:] - sig_arr[:-diff_step]
    tar_diff = tar_arr[diff_step:] - tar_arr[:-diff_step]
    
    for lag in range(0, max_lag):
        if len(sig_diff) - lag - window < 100:  # Guard sample size
            break
        s_slice = sig_diff[:len(sig_diff)-lag-window]
        t_slice = tar_diff[lag:len(tar_diff)-window]
        
        corr_coef = np.corrcoef(s_slice, t_slice)[0, 1]
        if np.isnan(corr_coef):
            continue
            
        if abs(corr_coef) > abs(best_corr):
            best_corr = corr_coef
            best_lag = lag
            
    return best_lag, float(best_corr)

# 2. Multi-Seed Evaluation Loop
seeds = list(range(42, 52))
all_seed_results = []

print("Running lag analysis across 10 seeds...")

# Load seed 42 first for visualization plots
log_42 = results_dir / "telemetry_log_42.json"
if not log_42.exists():
    print(f"Error: Seed 42 log file not found. Run train.py first.")
    exit(1)

with log_42.open("r") as fh:
    logs_42 = json.load(fh)

steps_42 = [x["step"] for x in logs_42]
loss_42 = [x["loss"] for x in logs_42]
sample_log = logs_42[0]
telemetry_keys = [k for k in sample_log.keys() if k not in ["step", "loss"]]
telemetry_data_42 = {k: [x[k] for x in logs_42] for k in telemetry_keys}

# Plotting Curves (Seed 42)
print("Saving seed 42 curves...")
plt.figure(figsize=(10, 5))
plt.plot(steps_42, loss_42, label="Loss", color="crimson", linewidth=2)
plt.title("Training Loss Curve (Seed 42)")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.savefig(results_dir / "loss_curve.png")
plt.close()

plt.figure(figsize=(12, 6))
for layer in ['linear', 'bilinear', 'gated_residual', 'output']:
    key = f"{layer}_grad_norm_ema"
    if key in telemetry_data_42:
         plt.plot(steps_42, telemetry_data_42[key], label=f"{layer} (EMA)")
plt.title("Layer Gradient Norms (EMA, Seed 42)")
plt.xlabel("Step")
plt.ylabel("Grad Norm")
plt.grid(True)
plt.legend()
plt.savefig(results_dir / "grad_norms.png")
plt.close()

plt.figure(figsize=(12, 6))
for layer in ['linear', 'bilinear', 'gated_residual', 'output']:
    key = f"{layer}_act_norm_ema"
    if key in telemetry_data_42:
         plt.plot(steps_42, telemetry_data_42[key], label=f"{layer} (EMA)")
plt.title("Layer Activation Norms (EMA, Seed 42)")
plt.xlabel("Step")
plt.ylabel("Activation Norm")
plt.grid(True)
plt.legend()
plt.savefig(results_dir / "act_norms.png")
plt.close()

plt.figure(figsize=(10, 5))
if "gated_residual_gate_mean_ema" in telemetry_data_42:
    plt.plot(steps_42, telemetry_data_42["gated_residual_gate_mean_ema"], label="Gate Mean (EMA)", color="blue")
plt.title("Gated Residual Gate Activation Average (EMA, Seed 42)")
plt.xlabel("Step")
plt.ylabel("Gate Output")
plt.grid(True)
plt.legend()
plt.savefig(results_dir / "gate_mean.png")
plt.close()


# Analyze all 10 seeds
for seed in seeds:
    seed_log_path = results_dir / f"telemetry_log_{seed}.json"
    with seed_log_path.open("r") as fh:
        logs = json.load(fh)
        
    loss = [x["loss"] for x in logs]
    
    # Calculate target (loss slope)
    window = 50
    loss_slope = []
    for t in range(len(loss)):
        if t + window < len(loss):
            changes = [abs(loss[i] - loss[i-1]) for i in range(t + 1, t + window)]
            loss_slope.append(np.mean(changes))
        else:
            loss_slope.append(0.0)
            
    loss_slope = np.array(loss_slope)
    telemetry_data = {k: [x[k] for x in logs] for k in telemetry_keys}
    
    seed_analysis = {}
    for key in telemetry_keys:
        if "ema" in key:
            lag, corr = get_best_lag_detrended(telemetry_data[key], loss_slope, max_lag=400)
            seed_analysis[key] = {
                "lag": lag,
                "correlation": corr
            }
    all_seed_results.append(seed_analysis)

# 3. Aggregate results across seeds
summary_stats = {}
for key in telemetry_keys:
    if "ema" in key:
        lags = [res[key]["lag"] for res in all_seed_results]
        corrs = [res[key]["correlation"] for res in all_seed_results]
        
        summary_stats[key] = {
            "mean_lag": float(np.mean(lags)),
            "std_lag": float(np.std(lags)),
            "mean_correlation": float(np.mean(corrs)),
            "std_correlation": float(np.std(corrs))
        }

# Find the best predictive signal (maximizing absolute mean correlation with mean_lag >= 50)
best_signal = None
best_lag = 0.0
best_corr = 0.0

for key, stats in summary_stats.items():
    if stats["mean_lag"] >= 50:
        if abs(stats["mean_correlation"]) > abs(best_corr):
            best_corr = stats["mean_correlation"]
            best_lag = stats["mean_lag"]
            best_signal = key

if best_signal is None:
    # Fallback to absolute highest
    for key, stats in summary_stats.items():
        if abs(stats["mean_correlation"]) > abs(best_corr):
            best_corr = stats["mean_correlation"]
            best_lag = stats["mean_lag"]
            best_signal = key

output_analysis = {
    "best_signal": best_signal,
    "best_lag": best_lag,
    "correlation": best_corr,
    "summary_stats": summary_stats,
    "raw_seeds": all_seed_results
}

# Write summary to disk
analysis_file = results_dir / "telemetry_analysis.json"
with analysis_file.open("w") as fh:
    json.dump(output_analysis, fh, indent=2)

print("\n--- Telemetry Lag Analysis (Detrended, 10 Seeds) ---")
print(f"Best Predictive Signal: {best_signal}")
print(f"Optimal Prediction Lead (Lag): {best_lag:.1f} steps")
print(f"Cross-Correlation Coefficient: {best_corr:.4f}")
print(f"Analysis results saved to: {analysis_file}")
print("---------------------------------------------------")
