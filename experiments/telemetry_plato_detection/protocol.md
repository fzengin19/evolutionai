# Protocol: Telemetry Plato Detection PoC

## 1. Research Hypothesis
> Can simple telemetry metrics collected from model layers during training (gradient norm, activation norm, gate average) predict model bottlenecks or loss plateaus *before* they are visible in the loss value itself?

We hypothesize that:
* Telemetry variables (specifically gradient/activation norm EMAs) exhibit a significant lead correlation with future loss plateaus.
* There exists a non-zero time-lag ($K > 0$ steps) at which the correlation between the telemetry signal $S(t)$ and the future loss gradient/plato status $L(t+K)$ is maximized.

---

## 2. Experimental Setup

### A. Minimal Architecture
* **Input Dimension:** 2 (from `make_moons` coordinates)
* **Hidden Dimension:** 32
* **Output Dimension:** 2 (binary classification logits)
* **Layers:**
  1. `Linear`: $h_1 = W_1 x + b_1$
  2. `Bilinear`: $h_2 = (W_2 h_1) \odot (W_3 h_1)$
  3. `Gated Residual`: $h_3 = h_2 + \sigma(W_4 h_2) \odot (W_5 h_2)$
  4. `Output`: $y = W_6 h_3 + b_6$

### B. Natural Plateau Dataset
* We use `sklearn.datasets.make_moons` with noise.
* No artificial learning rate drops or validation shift modifications will be applied. The model will run a standard training path until it naturally saturates (plateaus) on the classification boundary.

### C. Telemetry Metrics
For each of the main layers (`linear`, `bilinear`, `gated_residual`):
* **Activation Norm:** $L_2$ norm of the output tensor.
* **Mean Activation:** Average value of output tensor.
* **Gradient Norm:** $L_2$ norm of parameter gradients.
* **Gate Average:** Average value of sigmoid gate outputs in the Gated Residual layer.
* **EMA Values:** Exponential Moving Average ($\beta=0.99$) of all of the above.

---

## 3. Success Criteria
* **Automated Correlation Analysis:** Compute the cross-correlation between telemetry metrics $S(t)$ and future loss derivative $D(t) = |Loss(t + \text{lag}) - Loss(t)|$.
* **Benchmark Metric:** Identify a signal (e.g. `gated_residual_grad_norm_ema`) that achieves a peak cross-correlation coefficient $R > 0.60$ with a positive lag $K \ge 50$ steps, indicating predictive capability.
* Output `telemetry_analysis.json` containing:
  ```json
  {
    "best_signal": "...",
    "best_lag": K,
    "correlation": R
  }
  ```
