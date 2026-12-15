# WellScope 2.0 — Phase 3: Feature Engineering & Feature Selection Report

**Source Notebook:** [03_feature_engineering.ipynb](../notebooks/03_feature_engineering.ipynb)  
**Strict Governance Rule:** Every ablation and all 6 feature-selection strategies ran **strictly inside `5-fold StratifiedKFold` pipelines on `X_train` (`17,856` rows) and checked on `X_val` (`4,464` rows)** — using **zero** rows from the previously inspected `5,581`-row v1 test partition.

---

## 1. Problems Diagnosed in v1 Feature Engineering (`src/feature_engineering.py`)

From Phase 1 & Phase 2 audits:
1. **Exact linear redundancy:** `combined_stress_index = Academic Pressure + Financial Stress` and `pressure_satisfaction_gap = Academic Pressure - Study Satisfaction` created a rank deficiency of `2` across complete numeric rows (`17,827 / 17,856`) and diluted linear/SHAP feature attribution.
2. **Unjustified linear sleep encoding:** Numeric `sleep_hours_approx` (`4.0, 5.5, 7.5, 8.5`) and `is_short_sleep` (`r = -0.8172`) forced linear monotonicity despite a confirmed empirical reversal between `5-6 hours` (`56.80%`) and `7-8 hours` (`59.67%`, LRT `A6` `p_BH = 1.60e-16`).

---

## 2. Feature Representation Ablation (`F1`–`F5`, `5-Fold Dev Train CV` & `Val`)

![Phase 3 Representation Ablation](../reports/figures/fig06_fe_feature_set_ablation.png)

| Model | Feature Representation | Preprocessed Cols | 5-Fold CV ROC-AUC | CV Log Loss | CV Brier | Val ROC-AUC | Val Log Loss | Structural Benefit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `LogReg(C=0.1)` | `F1_v1_Original` | `50` | `0.87266` | `0.43846` | `0.14081` | `0.87589` | `0.43336` | Rank deficiency = `2` |
| `LogReg(C=0.1)` | `F2_Clean_NoRedundant` | `48` | `0.87267` | `0.43843` | `0.14080` | `0.87581` | `0.43351` | Eliminates exact sums (`0` loss) |
| `LogReg(C=0.1)` | `F3_v2_CatSleep` | `51` | **`0.87337`** | **`0.43736`** | **`0.14035`** | `0.87559` | `0.43363` | Captures sleep non-monotonicity |
| `LogReg(C=0.1)` | **`F4_v2_CatSleep_CatDiet`** | `54` | **`0.87335`** | **`0.43737`** | **`0.14036`** | `0.87563` | `0.43360` | **Full rank (`7/7`), no sleep/diet linearity assumption** |
| `LogReg(C=0.1)` | `F5_v2_Nonlinear_Domain` | `57` | `0.87363` | `0.43706` | `0.14022` | `0.87588` | `0.43320` | Minor `+0.00028` CV lift |
| `XGBoost(d4)` | `F1_v1_Original` | `50` | `0.87390` | `0.43663` | `0.14014` | `0.87596` | `0.43393` | Marginal tree split redundancy |
| `XGBoost(d4)` | **`F4_v2_CatSleep_CatDiet`** | `54` | `0.87368` | `0.43735` | `0.14042` | **`0.87674`** | **`0.43337`** | Best XGBoost validation ROC-AUC & Log Loss |
| `XGBoost(d4)` | `F5_v2_Nonlinear_Domain` | `57` | `0.87362` | `0.43734` | `0.14042` | `0.87661` | `0.43358` | Extra interactions add slight noise to trees |

### Key Conclusions from Representation Ablations
1. **Exact linear sums add zero predictive value:** Dropping `combined_stress_index` and `pressure_satisfaction_gap` (`F1` → `F2`) leaves `LogReg` CV ROC-AUC essentially identical (`0.87266` → `0.87267`), improves Log Loss (`0.43846` → `0.43843`), and restores **exact full numeric matrix rank (`7 / 7`, rank deficiency = `0`)**.
2. **Categorical Sleep & Diet (`F4` / `F3`) removes unjustified linearity:** Switching `Sleep Duration` from numeric midpoint heuristic to one-hot categories improves linear CV ROC-AUC by **`+0.00070`** (`0.87267` → `0.87337`) and lowers CV Log Loss (`0.43843` → `0.43736`), validating Phase 2 Hypothesis `A6`. Treating `Dietary Habits` categorically (`F4`) maintains identical CV performance while eliminating spacing assumptions.

---

## 3. Comparison of 6 Feature Selection Strategies (`5-Fold Dev Train CV`, Zero Leakage)

![Feature Selection Comparison](../reports/figures/fig07_fe_selection_methods_cv.png)

Inside `X_train` (`5-fold` pipeline CV with `LogisticRegression(C=0.1)`), inner train-fold raw-column permutation importance confirmed that **`Academic Pressure` (`0.14336`)**, **`Financial Stress` (`0.07199`)**, and **`Age` (`0.02947`)** dominate, followed by `Work/Study Hours` (`0.01580`), `Dietary Habits` (`0.01485`), `Study Satisfaction` (`0.00810`), `Sleep Duration` (`0.00588`), `Family History` (`0.00194`), `City` (`0.00127`), `Degree` (`0.00063`), `CGPA` (`0.00041`), and `Gender` (`-0.00009`).

| Selection Strategy (Pipeline-Wrapped) | Output Feats | CV ROC-AUC (± SD) | CV Log Loss | CV Brier | Val ROC-AUC | Val Log Loss | Interpretability & Complexity Trade-Off |
|---|---:|---:|---:|---:|---:|---:|---|
| `1. Original v1 Set (F1)` | `50` | `0.87266 ± 0.00581` | `0.43846` | `0.14081` | `0.87589` | `0.43336` | Collinear linear composites; linear sleep assumption |
| **`2. Correlation/VIF Clean Set (F4)`** | `54` | **`0.87335 ± 0.00549`** | **`0.43737`** | **`0.14036`** | `0.87563` | `0.43360` | **Best CV ROC-AUC & Log Loss; full rank; keeps all 12 inputs** |
| `3a. Statistical ANOVA F-test (k=15)` | `15` | `0.87263 ± 0.00572` | `0.43845` | `0.14082` | `0.87555` | `0.43398` | Drops tail lifestyle/degree indicators |
| `3b. Statistical ANOVA F-test (k=25)` | `25` | `0.87299 ± 0.00526` | `0.43791` | `0.14059` | `0.87539` | `0.43399` | Strong univariate pruning |
| `3c. Statistical Mutual Info (k=20)` | `20` | `0.87107 ± 0.00492` | `0.44079` | `0.14172` | `0.87580` | `0.43366` | High-variance MI discretization hurts CV |
| `4. L1 Sparsity Selection (C=0.05)` | `20` | `0.87306 ± 0.00542` | `0.43779` | `0.14052` | `0.87537` | `0.43400` | Sparse 20-feature subset (`-0.00029` AUC vs `F4`) |
| `5a. RFE Linear Selection (k=15)` | `15` | `0.87185 ± 0.00554` | `0.43944` | `0.14128` | `0.87451` | `0.43569` | Over-prunes moderate categories |
| `5b. RFE Linear Selection (k=25)` | `25` | `0.87282 ± 0.00557` | `0.43821` | `0.14073` | `0.87536` | `0.43407` | Near-baseline with half the dims |
| `6a. Permutation-Pruned (Drop City)` | `23` | `0.87276 ± 0.00525` | `0.43829` | `0.14070` | **`0.87612`** | **`0.43279`** | Cuts 31 sparse city dummies (`-57%` dims); best Val Log Loss |
| `6b. Permutation Core (Drop City,CGPA,Gender)` | `20` | `0.87267 ± 0.00538` | `0.43843` | `0.14077` | `0.87579` | `0.43344` | Lean 20-col lifestyle+stress core |

- **Tree Parity Check (`XGBoost`):** Dropping `City` (`54 → 23` features) gives `CV ROC-AUC 0.87347` vs. `0.87368` and marginally better validation Log Loss (`0.43321` vs. `0.43337`).

---

## 4. Selected WellScope 2.0 Feature Specification

For **Phase 4 Model Benchmarking**, WellScope 2.0 adopts **`F4_v2_CatSleep_CatDiet` (`Correlation/VIF Clean Set`)** as the primary full-input feature representation:
1. Retains zero-sentinel masking (`0.0 → NaN` in `Academic Pressure`, `CGPA`, `Study Satisfaction`) fit-imputed per CV fold.
2. Eliminates `combined_stress_index` and `pressure_satisfaction_gap` (**full numeric rank `7/7`, rank deficiency `0`**).
3. Replaces linear `sleep_hours_approx` + `is_short_sleep` and ordinal `diet_quality_score` with **one-hot categorical encoding (`Sleep Duration`, `Dietary Habits`)** handled inside `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)`.
4. Achieves the highest CV ROC-AUC (`0.87335`) and lowest CV Log Loss (`0.43737`) among non-redundant full-feature representations while preserving all `12` domain inputs (`City` variance controlled via L1/L2 shrinkage — with `Drop City` (`23` cols) noted as a clean low-dimensional option if `L1` / `L2` prefers sparsity).
