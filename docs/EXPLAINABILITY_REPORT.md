# WellScope 2.0 — Phase 6: Explainable Machine Learning Report

**Source Notebook:** [06_model_interpretability.ipynb](../notebooks/06_model_interpretability.ipynb)  
**Production Utility:** [src/explainability.py](../src/explainability.py)  
**Explained Model:** Tuned `LogisticRegression_v2` (`L2, C=0.03`, `feature_mode="v2"`, `54` full-rank features, `threshold = 0.40`).

> [!IMPORTANT]
> **Non-Causal Explanation Disclaimer:** Global coefficients, permutation drops, and local log-odds contributions decompose **how the model weights statistical survey patterns** — they do **not** identify biological or psychological causes of why any individual experiences depression.

---

## 1. Why Closed-Form Log-Odds Decomposition (and No SHAP Dependency)

- Phase 4 & 5 showed `LogisticRegression_v2` matches `XGBoost` within `+0.00052` validation ROC-AUC while eliminating overfitting gaps (`0.00137`).
- Because every numeric feature is zero-mean `StandardScaler`-transformed and categorical features are one-hot encoded inside a linear log-odds boundary, **direct additive weight decomposition** equals linear SHAP up to the reference baseline constant, runs instantaneously in sub-millisecond production latency, requires zero Monte Carlo sampling, and adds zero external dependencies (`shap`, `numba`, `llvmlite` omitted cleanly per guidelines).
- Regularized **Fisher information Wald 95% confidence intervals** quantify coefficient precision across all `54` transformed columns.

---

## 2. Global Model Weights & Validation Permutation Importance

![Global Coefficients and Odds Ratios](../reports/figures/fig15_global_coefficients_and_or.png)
![Validation Permutation Importance](../reports/figures/fig16_val_permutation_importance.png)

### 2.1 Top Global Predictors (`X_val` Permutation Importance, `n = 4,464`, `20` repeats)

| Raw Feature | Val ROC-AUC Drop (± SD) | Val Log Loss Increase (± SD) | Representative Transformed Log-Odds Weight (95% OR CI) |
|---|---:|---:|---|
| **`Academic Pressure`** | **`0.15776`** `±0.00347` | **`0.21805`** `±0.00588` | `+1.1471` per SD (`OR = 3.149 [3.015, 3.290]`) |
| **`Financial Stress`** | **`0.07232`** `±0.00360` | **`0.10360`** `±0.00538` | `+0.8130` per SD (`OR = 2.255 [2.165, 2.348]`) |
| **`Age`** | **`0.03104`** `±0.00238` | **`0.04653`** `±0.00352` | `-0.5397` per SD (`OR = 0.583 [0.555, 0.612]`) |
| **`Work/Study Hours`** | **`0.01831`** `±0.00139` | **`0.02718`** `±0.00188` | `+0.4363` per SD (`OR = 1.547 [1.488, 1.609]`) |
| **`Dietary Habits`** | **`0.01764`** `±0.00167` | **`0.02633`** `±0.00243` | `Unhealthy: +0.5739 (OR=1.775)`; `Healthy: -0.4523 (OR=0.636)` |
| **`Study Satisfaction`** | **`0.01017`** `±0.00082` | **`0.01469`** `±0.00120` | `-0.2840` per SD (`OR = 0.753 [0.724, 0.783]`) |
| `Sleep Duration` | `0.00333` `±0.00063` | `0.00526` `±0.00092` | `<5h: +0.3804 (OR=1.463)`; `7-8h: +0.1023`; `5-6h: +0.0060`; `>8h: -0.2885 (OR=0.749)` |
| `Family History` | `0.00146` `±0.00062` | `0.00224` `±0.00091` | `+0.1370` (`OR = 1.147 [1.103, 1.192]`) |
| `CGPA` | `0.00053` `±0.00025` | `0.00078` `±0.00036` | Negligible practical impact |
| `City` | `0.00045` `±0.00048` | `0.00064` `±0.00073` | Small regional offsets (`Mumbai -0.299`, `Hyderabad +0.264`, etc.) |
| `Degree` | `0.00043` `±0.00027` | `0.00055` `±0.00043` | Minor tier adjustments (`CIs` span `1.0`) |
| `Gender` | `-0.00002` `±0.00002` | `-0.00002` `±0.00003` | Zero discriminative effect (L2 shares baseline offset equally across `Male`/`Female`) |

### Interpretability Improvements Over v1
1. Removing `combined_stress_index` & `pressure_satisfaction_gap` eliminated coefficient splitting: in v1, `Academic Pressure` and `Financial Stress` weights were diluted into redundant linear sums; in v2, each predictor receives its unsplit weight (`+1.1471` and `+0.8130`).
2. Categorical `Sleep Duration` one-hot weights recover the true non-monotonic rank order (`<5h > 7-8h >= 5-6h > >8h`), matching Phase 2 hypothesis `A6`.

---

## 3. Exact Local Log-Odds Decomposition & Verification

![Local Waterfall Examples](../reports/figures/fig17_local_waterfall_examples.png)

In [src/explainability.py](../src/explainability.py), `explain_local_predictions()` maps every transformed weight $\beta_j x_j$ back to the `12` original questionnaire inputs:

$$\text{logit}(\hat{p}_i) = \beta_0 + \sum_{g \in \text{12 raw inputs}} \text{contrib}_g(x_i), \qquad \hat{p}_i = \sigma(\text{logit}(\hat{p}_i))$$

**Mathematical Verification Across All `4,464` Validation Records:**
- **`Max |reconstructed_logit - pipeline.decision_function(x)| = 8.882 × 10⁻¹⁶`**
- **`Max |expit(reconstructed_logit) - pipeline.predict_proba(x)| = 2.220 × 10⁻¹⁶`** (exact IEEE-754 float64 precision).

As shown in `fig17`:
- **High-Risk True Positive (`Val #8`, `P = 97.6%`, `logit = +3.71`):** Elevated by `Academic Pressure = 5.0`, `Financial Stress = 5.0`, `Work/Study Hours = 12.0`, and `Age = 24.0`, partially offset by `Dietary Habits = Healthy`.
- **Borderline Case (`Val #752`, `P = 41.1%`, `logit = -0.36`):** Elevated by `Financial Stress = 4.0`, balanced against lower age risk (`Age = 33.0`) and `Study Satisfaction = 4.0`.
- **Lower-Risk True Negative (`Val #7`, `P = 7.0%`, `logit = -2.59`):** Driven below threshold by `Financial Stress = 1.0`, `Academic Pressure = 2.0`, `Age = 34.0`, and `Dietary Habits = Healthy`.
