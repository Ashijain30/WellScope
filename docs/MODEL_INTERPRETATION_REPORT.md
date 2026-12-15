# Phase 4: Model Interpretation Report

**Project:** WellScope – Lifestyle & Mental Well-Being Analytics  
**Source Notebook:** [04_model_interpretation.ipynb](../notebooks/04_model_interpretation.ipynb)  
**Model Artifact Inspected:** `artifacts/wellscope_track_a_model.joblib` (`LogisticRegression`, `C=0.05`)  
**Prior Phase:** [Phase 3 Model Development Report](MODEL_DEVELOPMENT_REPORT.md)

> **Ethical & Analytical Disclaimer:** Feature importance and individual prediction breakdowns describe statistical associations learned by the model from self-reported survey data. They do **not** imply causation, and the model is strictly for educational analytics—**not** clinical diagnosis.

---

## 1. Model & Interpretation Strategy

- **Selected Model Inspected:** Frozen Track A `LogisticRegression` (`C=0.05`, `solver='lbfgs'`, `max_iter=1000`, intercept $b_0 = +0.4461$) with `50` preprocessed features (`12` standardized numeric/engineered features + `38` one-hot categorical indicators). No retraining was performed.
- **Why SHAP Was Skipped:** `shap` is not installed in the current environment, and because our final model is an L2-regularized `LogisticRegression` with standardized numeric features, exact global weights (coefficients & odds ratios) and exact additive local attributions ($w_j \cdot x_j$) are directly available in closed form without extra dependencies or complexity.
- **Complementary Raw-Column Check:** We paired model coefficients with **permutation importance** (`roc_auc`, `10` repeats) on the Validation set (`n = 4,464`) across the `12` raw input columns so collinear interaction features and multi-category `City` dummies can be evaluated at the original survey-question level.

---

## 2. Global Feature Importance

### 2.1 Standardized Numeric & Engineered Coefficients

*(Numeric weights reflect a **+1 standard deviation** increase; binary one-hot weights reflect toggling `0` $\to$ `1`.)*

| Rank (Overall) | Feature | Coefficient ($w_j$) | Odds Ratio ($e^{w_j}$) | Direction of Association |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `combined_stress_index` | +0.5749 | 1.7769 | Higher combined academic + financial stress $\to$ higher predicted risk |
| 2 | `Age` | -0.5523 | 0.5756 | Older respondents $\to$ lower predicted risk |
| 3 | `Academic Pressure` | +0.5351 | 1.7077 | Higher academic pressure $\to$ higher predicted risk |
| 4 | `Work/Study Hours` | +0.4431 | 1.5575 | More daily work/study hours $\to$ higher predicted risk |
| 5 | `Financial Stress` | +0.4405 | 1.5535 | Higher financial stress $\to$ higher predicted risk |
| 6 | `diet_quality_score` | -0.4259 | 0.6532 | Healthier dietary habits $\to$ lower predicted risk |
| 7 | `pressure_satisfaction_gap` | +0.3876 | 1.4735 | Pressure exceeding study satisfaction $\to$ higher predicted risk |
| 18 | `sleep_hours_approx` | -0.1384 | 0.8707 | Longer sleep duration $\to$ lower predicted risk |
| 19 | `family_history_flag` | +0.1381 | 1.1481 | Family history (`Yes`) $\to$ higher predicted risk |
| 29 | `is_short_sleep` | +0.0932 | 1.0977 | Short sleep (`< 5 hours`) $\to$ higher predicted risk |
| 37 | `CGPA` | +0.0635 | 1.0656 | Very weak positive weight |
| 45 | `Study Satisfaction` | -0.0287 | 0.9717 | Mostly absorbed by `pressure_satisfaction_gap` |

*(Selected `City` one-hot indicators also appear among the top 20 by $|w_j|$, e.g., `City_Mumbai` `-0.3426`, `City_Hyderabad` `+0.2878`, `City_Jaipur` `-0.2616`, though each covers only a small share of respondents.)*

### 2.2 Raw-Column Permutation Importance (Validation Set, Metric = ROC-AUC)

| Rank | Raw Input Column | Mean ROC-AUC Drop | SD |
| :-: | :--- | :---: | :---: |
| 1 | `Academic Pressure` | 0.15879 | 0.00324 |
| 2 | `Financial Stress` | 0.07244 | 0.00374 |
| 3 | `Age` | 0.03070 | 0.00204 |
| 4 | `Work/Study Hours` | 0.01878 | 0.00133 |
| 5 | `Dietary Habits` | 0.01786 | 0.00165 |
| 6 | `Study Satisfaction` | 0.01004 | 0.00081 |
| 7 | `Sleep Duration` | 0.00315 | 0.00062 |
| 8 | `Family History of Mental Illness` | 0.00148 | 0.00055 |
| 9 | `Degree` | 0.00054 | 0.00027 |
| 10 | `CGPA` | 0.00053 | 0.00029 |
| 11 | `City` | 0.00046 | 0.00057 |
| 12 | `Gender` | -0.00001 | 0.00001 |

**Key Takeaway:** Permutation importance clarifies what collinear linear weights hide: `Academic Pressure` (`0.1588`) and `Financial Stress` (`0.0724`) drive the overwhelming majority of model discrimination, `Study Satisfaction` (`0.0100`) matters meaningfully even though `pressure_satisfaction_gap` absorbed its direct coefficient, and `City`, `Degree`, `CGPA`, and `Gender` add virtually no global ROC-AUC lift (`< 0.0006`).

---

## 3. Actual Untouched Test Prediction Examples

Four real test-set records (`n = 5,581` split) illustrate how log-odds contributions ($w_j \cdot x_j$) combine with intercept $b_0 = +0.4461$:

| Case (Test Index) | Key Raw Profile | Predicted Prob | Pred / Actual | Dominant Log-Odds Drivers ($w_j \cdot x_j$) |
| :--- | :--- | :---: | :---: | :--- |
| **Case 1: High-Confidence TP** (`idx=2896`) | Female, Age `19`, Academic Pressure `5`, Financial Stress `5`, Work/Study `12h`, Sleep `<5h`, Diet `Unhealthy`, Study Sat `2` | `0.9964` | `1` / `1` | `combined_stress_index` (`+1.000`), `Age` (`+0.769`), `Academic Pressure` (`+0.723`), `Work/Study Hours` (`+0.580`), `Financial Stress` (`+0.571`), `pressure_satisfaction_gap` (`+0.534`) |
| **Case 2: High-Confidence TN** (`idx=3243`) | Male, Age `34`, Academic Pressure `1`, Financial Stress `1`, Work/Study `4h`, Sleep `7-8h`, Diet `Healthy`, Study Sat `4` | `0.0075` | `0` / `0` | `combined_stress_index` (`-1.148`), `Age` (`-0.919`), `Academic Pressure` (`-0.833`), `Financial Stress` (`-0.653`), `pressure_satisfaction_gap` (`-0.607`), `diet_quality_score` (`-0.583`) |
| **Case 3: Borderline** (`idx=1208`) | Male, Age `33`, Academic Pressure `2`, Financial Stress `5`, Work/Study `6h`, Sleep `7-8h`, Diet `Unhealthy`, Study Sat `4`, `Hyderabad` | `0.5000` (`0.499994`) | `0` / `1` | Positive `Financial Stress` (`+0.571`), `diet_quality_score` (`+0.484`), `City_Hyderabad` (`+0.288`) nearly cancel negative `Age` (`-0.806`), `Academic Pressure` (`-0.444`), `pressure_satisfaction_gap` (`-0.417`) |
| **Case 4: False Negative** (`idx=4932`) | Male, Age `24`, Academic Pressure `1`, Financial Stress `3`, Work/Study `7h`, Sleep `>8h`, Diet `Unhealthy`, Study Sat `2` | `0.3310` | `0` / `1` | Low `Academic Pressure` (`-0.833`), `combined_stress_index` (`-0.611`), `pressure_satisfaction_gap` (`-0.227`), and `>8h` sleep (`-0.178`) outweigh `Unhealthy` diet (`+0.484`) and `Age` (`+0.206`) |

---

## 4. Model Limitations

1. **Not Causal:** Learned weights capture cross-sectional survey associations; they cannot prove that reducing study hours or stress causes lower depression risk.
2. **Self-Report & Base-Rate Bias:** Survey self-reports (`58.55%` positive rate) do not reflect clinical diagnosis or general student population prevalence.
3. **Linear Additivity & Collinearity:** The model assumes additive log-odds effects across features, and correlated engineered features (`combined_stress_index`, `pressure_satisfaction_gap`) divide weight with their raw components.
4. **False Negatives (`500` on Test):** As Case 4 demonstrates, individuals reporting low academic pressure and long sleep can still report `Depression = 1` due to personal, social, or clinical factors absent from the survey.
5. **City Artifacts:** Small per-city coefficients reflect minor sample fluctuations rather than actionable geographic predictors (permutation ROC-AUC drop `0.00046`).
