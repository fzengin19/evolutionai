# Scout Report: Failure Modes and Pitfalls in Neural Architecture Search (NAS)

This report distills key findings from 2020-2026 literature on the known failure modes, documented cases, papers, and mitigations across six critical dimensions of NAS and Hyperparameter Optimization (HPO).

---

## 1. NAS Performance Predictors Trained on Probe/Proxy Signals
* **Failure Mode (Rank Correlation Collapse in Top-k Region):** While predictors show high global rank correlation (e.g., Kendall's $\tau$ or Spearman's $\rho$ across the entire search space), they suffer from severe rank correlation collapse when restricted to the top-k region (the highest-performing models). Furthermore, many complex predictors fail to outperform simple "zero-cost" baselines like parameter count or FLOPs.
* **Documented Cases & Papers:**
  * *White et al. (NeurIPS 2021)* - *"How Powerful are Performance Predictors in Neural Architecture Search?"* evaluated 31 predictors, showing that simple baselines (like parameter count or FLOPs) often outperform many complex predictors. They introduced the concept of sparse Kendall's Tau and top-k selection correlation to diagnose this.
* **Standard Mitigations:**
  * **Ranking Losses:** Train predictors using pairwise or listwise ranking loss (e.g., Hinge Loss or ListNet) rather than regression loss (MSE) to optimize relative order rather than absolute accuracy.
  * **Local/Top-k Training Data:** Bias training data distributions toward high-performing architectures using active learning or iterative refinement.
  * **Hybrid Predictors:** Combine model-based predictors with zero-cost proxies (e.g., OMNI-NAS).

---

## 2. Zero-Cost Proxies (ZCPs) Failing After Training Starts
* **Failure Mode (Correlation Decay):** Zero-cost proxies (e.g., NASWOT, SynFlow, SNIP, GradNorm) compute metrics at initialization ($t=0$) using a single minibatch. Once training starts ($t > 0$), their rank correlation with final performance decays rapidly. This occurs because weight updates break the Gaussian initialization assumptions of the ZCPs, and they fail to capture dynamic trainability issues (vanishing/exploding gradients or convergence stability).
* **Documented Cases & Papers:**
  * *Abdelfattah et al. (ICLR 2021)* - *"Zero-Cost Proxies for Lightweight NAS"* established the use of single-minibatch scores but noted validation decay.
  * *"NAS-Bench-Suite-Zero" (2022)* systematically evaluated these proxies and highlighted the top-rank gap and generalization failures.
  * *AZ-NAS (2026)* and *InTrain (2026)* analyze "intrinsic trainability" invariants and ZCP inconsistencies.
* **Standard Mitigations:**
  * **Ensemble Proxies:** Combine multiple diverse proxies (e.g., GreenFactory, AZ-NAS) measuring different traits (expressivity, progressivity, trainability).
  * **Automated Proxy Discovery:** Use symbolic regression or genetic programming (e.g., *EZNAS*) to discover generalizable proxies.
  * **Transition to Multi-Fidelity:** Use ZCPs strictly as a warmup/pruning filter before transitioning to early-stopped training.

---

## 3. Successive Halving / Hyperband Censoring Bias
* **Failure Mode (Short-Horizon / Censoring Bias):** Multi-fidelity algorithms like Successive Halving (SHA) and Hyperband evaluate candidates at low budgets (e.g., 1 epoch) and prune underperformers. This introduces censoring bias (early truncation) under the assumption that early rank correlates with final rank. When learning curves cross, "slow-starters" (e.g., models with lower learning rates or heavy regularization like dropout) are aggressively pruned early on, despite their higher convergence accuracy.
* **Documented Cases & Papers:**
  * *Wu et al. (2018)* - *"Understanding short-horizon bias in stochastic meta-optimization"* (foundational short-horizon analysis).
  * *Mohr & van Rijn (2022)* - Used the Learning Curves Database (LCDB 1.1) to show that learning curves frequently cross, rendering early-discarding strategies ineffective.
* **Standard Mitigations:**
  * **Learning Curve Extrapolation (LCE):** Predict final performance using GPs or Prior-Data Fitted Networks (like LC-PFN) rather than raw intermediate scores.
  * **BOHB (Bayesian Optimization Hyperband):** Combine Hyperband's efficiency with Bayesian Optimization guidance.
  * **Adaptive Budgeting:** Refine budget allocation brackets dynamically to reduce pruning speed.

---

## 4. Active-Learning / Bayesian-Optimization Surrogate Feedback Loops
* **Failure Mode:** Surrogate models (e.g., GPs or GCNs) in active-learning or BO-guided NAS iteratively select their own training data based on acquisition functions (e.g., EI). This triggers:
  1. *Exploitation Collapse:* Repeatedly sampling from a narrow local region, trapping the search in local optima.
  2. *Distribution/Covariate Shift:* Training data becomes highly biased. The surrogate's predictions outside this narrow region become highly inaccurate (hallucinating performance).
* **Documented Cases & Papers:**
  * *"Self-Correcting Bayesian Optimization" (SCoreBO)* and *"HIPE" (Hyperparameter-Informed Predictive Exploration)* analyze feedback loops and out-of-distribution errors.
* **Standard Mitigations:**
  * **Ensemble Predictors:** Use neural ensembles to estimate model uncertainty.
  * **Uncertainty-Aware Acquisition:** Use acquisition functions that balance exploration and exploitation (e.g., UCB with adjusted exploration weight).
  * **Iterative Re-weighting:** Apply density ratio estimation or policy-aware training to align training and query distributions.

---

## 5. Learning-Curve Extrapolation Unreliability at Very Short Horizons
* **Failure Mode:** Extrapolating learning curves from very short horizons (e.g., 1-5 epochs) to predict long-term performance is highly unreliable. Early trajectories are dominated by optimization noise (learning rate warmup, initialization shifts), and small errors in initial slope estimation compound exponentially over the extrapolation horizon.
* **Documented Cases & Papers:**
  * *Pfeiffer et al. (NeurIPS 2023)* - *"Learning Curve Extrapolation with Prior-Data Fitted Networks"* showed that standard parametric models (Weibull, multi-power laws) are extremely unstable at short horizons.
* **Standard Mitigations:**
  * **Prior-Data Fitted Networks (LC-PFN):** Use transformer-based models pre-trained on synthetic learning curves to perform Bayesian inference and provide calibrated uncertainty estimates.
  * **Difficulty-Aware LCE (DA-LCE):** Adapt extrapolation priors based on task-level complexity.

---

## 6. Function-Preserving Network Growth (Net2Net/GradMax) Evaluation Pitfalls
* **Failure Mode (Short Probe vs. Post-Commit Mismatch):** Growth operators decide where to add capacity based on a "short probe" (e.g., evaluating gradient norm or short-term loss drop). This mismatches long-term "post-commit" outcomes due to:
  1. *Redundancy/Symmetry:* Duplicated weights (as in Net2Net) receive identical gradients and fail to learn distinct features.
  2. *RMS Scale Mismatch:* Adding layers shifts activation magnitudes, destabilizing downstream optimization.
  3. *Greedy Optimization Collapse:* Optimizing for immediate gradient steps (like GradMax) traps the model in long-term sub-optimal regions.
* **Documented Cases & Papers:**
  * *Evci et al. (ICLR 2022)* - *"GradMax: Growing Neural Networks using Gradient Information"* highlights symmetry and SVD initialization.
  * *Masked Structural Growth (MSG) (ICLR 2024)* - Identifies structural scaling issues and train-test mismatches, proposing masked growth to decouple weight initialization and growth.
* **Standard Mitigations:**
  * **SVD Weight Initialization:** Apply SVD (as in GradMax) to initialize new weights, breaking symmetry and ensuring distinct gradient signals.
  * **Symmetric Masking:** Use MSG (Masked Structural Growth) to decouple the growth operation from initialization, preventing destructive signal shifts.
  * **Variance/RMS Transfer:** Rescale activation layers after growth to maintain statistical consistency.
