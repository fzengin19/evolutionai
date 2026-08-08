# Seed-0 Tabular Predictor / Feature Diagnostic

**This is a ranking + feature diagnostic, NOT a commit predictor.** It exists to see whether the cheap early probe carries any rank signal into the expensive later probe on THIS one real-scale run.

## Hard caveats (read before any number)

- **Selection bias / censoring is the dominant caveat.** N=50 covers all 200 candidates, but N=200 only the 40 the composite selector promoted and N=400 only 15. Every transfer metric below is measured INSIDE that top-ranked survivor set, so correlations and lift are optimistic for the full population and cannot be read as population-level predictive power.
- **Tiny N.** 40 candidates reach N=200, 15 reach N=400. LOO ridge on this is a diagnostic ceiling, not a trained model.
- **Model fallback.** XGBoost/sklearn are ABSENT in this environment; the model is a numpy closed-form ridge with leave-one-out validation. A GBM would overfit 15-40 rows regardless.
- **Promotion is not an outcome.** `promoted_to_next_tier` is null on every row; the manifest's promotions_per_tier is a deterministic composite of the logged features, so predicting it merely re-derives the selector formula (heuristic imitation) -- it is not modelled here.
- **Relative size, not absolute.** The size feature is `lego_param_frac` (island params / base params), which is scale-invariant. Absolute `param_mparam_same_scale_only` is kept only as a same-scale diagnostic: a 3M graft is a huge fraction on a 5M base and a small one on the 57M base, so absolute Mparam means opposite things across scales. This is now ENFORCED programmatically -- `transfer_task` detects when the feature rows span more than one scale profile (`cross_scale`) and DROPS the absolute feature from the matrix (`dropped_absolute_features`), keeping only the relative `lego_param_frac`. On single-scale seed-0 nothing is dropped.

## Rows by tier

| Tier | N steps | Candidates |
|---:|---:|---:|
| 0 | 20 | 200 |
| 1 | 50 | 200 |
| 2 | 200 | 40 |
| 3 | 400 | 15 |

## Transfer tasks (LOO ridge)

| Task | feat set | n | LOO Spearman | 95% CI | Kendall | MAE | RMSE |
|---|---|---:|---:|---|---:|---:|---:|
| N50->N200 (arch prior) | arch | 40 | 0.7370 (p=0.000) | [0.51, 0.86] | 0.5462 | 0.00013 | 0.00018 |
| N50->N200 (early probe) | early | 40 | 0.7709 (p=0.000) | [0.63, 0.85] | 0.5333 | 0.00014 | 0.00019 |
| N50->N200 (combined) | combined | 40 | 0.8657 (p=0.000) | [0.74, 0.92] | 0.6744 | 0.00010 | 0.00013 |
| N50->N400 (early probe) | early | 15 | 0.4429 (p=0.098) | [-0.03, 0.70] | 0.2381 | 0.00032 | 0.00039 |
| N200->N400 (early probe) | early | 15 | 0.2357 (p=0.398) | [-0.32, 0.64] | 0.1238 | 0.00037 | 0.00041 |
| N200->N400 (combined) | combined | 15 | 0.3893 (p=0.152) | [-0.24, 0.81] | 0.2571 | 0.00037 | 0.00045 |

## Top-k lift vs random

| Task | k | top-k mean | overall mean | lift | top-k recall | random recall |
|---|---:|---:|---:|---:|---:|---:|
| N50->N200 (arch prior) | 10 | 0.00628 | 0.00581 | 0.00047 | 0.70 | 0.25 |
| N50->N200 (early probe) | 10 | 0.00620 | 0.00581 | 0.00039 | 0.50 | 0.25 |
| N50->N200 (combined) | 10 | 0.00626 | 0.00581 | 0.00045 | 0.60 | 0.25 |
| N50->N400 (early probe) | 3 | 0.00758 | 0.00735 | 0.00023 | 0.00 | 0.20 |
| N200->N400 (early probe) | 3 | 0.00751 | 0.00735 | 0.00016 | 0.00 | 0.20 |
| N200->N400 (combined) | 3 | 0.00755 | 0.00735 | 0.00020 | 0.00 | 0.20 |

## Single-feature rank signal (no model -> cannot overfit)

The most trustworthy view: Spearman of each lone early feature against the later outcome, within the promoted set.

### N50->N200 (arch prior) (n=40)

| Feature | Spearman | p |
|---|---:|---:|
| has_sigmoid | -0.8264 | 0.000 |
| has_softmax | 0.4124 | 0.008 |
| has_differential | 0.3249 | 0.041 |
| has_mamba2 | 0.3138 | 0.049 |
| has_sparse | 0.2913 | 0.068 |
| has_relu2 | 0.2412 | 0.134 |
| depth | 0.2280 | 0.157 |
| n_hyper_ports | 0.1453 | 0.371 |

### N50->N200 (early probe) (n=40)

| Feature | Spearman | p |
|---|---:|---:|
| n50_early_slope | 0.7946 | 0.000 |
| n50_improvement_acceleration | 0.7467 | 0.000 |
| n50_late_slope | -0.6353 | 0.000 |
| n50_max_loss_spike_pct | 0.5515 | 0.000 |
| n50_loss_drop_vs_base_last | -0.2970 | 0.063 |
| n50_island_grad_alive_ratio | nan | nan |

### N50->N200 (combined) (n=40)

| Feature | Spearman | p |
|---|---:|---:|
| has_sigmoid | -0.8264 | 0.000 |
| n50_early_slope | 0.7946 | 0.000 |
| n50_improvement_acceleration | 0.7467 | 0.000 |
| n50_late_slope | -0.6353 | 0.000 |
| n50_max_loss_spike_pct | 0.5515 | 0.000 |
| has_softmax | 0.4124 | 0.008 |
| has_differential | 0.3249 | 0.041 |
| has_mamba2 | 0.3138 | 0.049 |

### N50->N400 (early probe) (n=15)

| Feature | Spearman | p |
|---|---:|---:|
| n50_loss_drop_vs_base_last | -0.5000 | 0.058 |
| n50_early_slope | 0.1464 | 0.603 |
| n50_improvement_acceleration | -0.1429 | 0.612 |
| n50_late_slope | 0.1357 | 0.630 |
| n50_max_loss_spike_pct | 0.1084 | 0.701 |
| n50_island_grad_alive_ratio | nan | nan |

### N200->N400 (early probe) (n=15)

| Feature | Spearman | p |
|---|---:|---:|
| n50_loss_drop_vs_base_last | 0.3929 | 0.147 |
| n50_late_slope | -0.3571 | 0.191 |
| n50_improvement_acceleration | 0.1964 | 0.483 |
| n50_early_slope | 0.1250 | 0.657 |
| n50_max_loss_spike_pct | 0.1084 | 0.701 |
| n50_island_grad_alive_ratio | nan | nan |

### N200->N400 (combined) (n=15)

| Feature | Spearman | p |
|---|---:|---:|
| n50_loss_drop_vs_base_last | 0.3929 | 0.147 |
| n50_late_slope | -0.3571 | 0.191 |
| has_relu2 | 0.3273 | 0.234 |
| has_sigmoid | -0.2291 | 0.411 |
| n50_improvement_acceleration | 0.1964 | 0.483 |
| n_hyper_ports | 0.1964 | 0.483 |
| ffn_mult_mean | -0.1918 | 0.493 |
| has_mamba | 0.1816 | 0.517 |

## Interpretation

- Read the single-feature table first: if a cheap N=50 signal (e.g. `n50_loss_drop_vs_base_last`) rank-correlates with the N=400 outcome even inside the survivor set, that is a genuine (if optimistic) hint that the short probe orders candidates the same way the long probe would.
- A LOO Spearman whose 95% CI straddles 0 means the multi-feature model adds nothing trustworthy at this N -- expected, and not a failure.
- None of this licenses a commit decision or a learned selector on the real base. The next real signal must come from either more seeds at this scale or a scale-transfer test (see the 5M pilot protocol).

