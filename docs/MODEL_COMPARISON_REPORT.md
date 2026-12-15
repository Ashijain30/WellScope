# WellScope 2.0 — Phase 4: Model Comparison & Selection Report

**Source Notebook:** [04_model_benchmarking.ipynb](../notebooks/04_model_benchmarking.ipynb)  
**Feature Representation:** Phase 3-selected `feature_mode="v2"` (`54` full-rank features; zero-sentinel normalization, dropped exact linear sums, categorical `Sleep Duration` & `Dietary Habits`, training-fold scaling/encoding).  
**Development Partition Rule:** All tuning (`3-fold` inner `RandomizedSearchCV`, `random_state=42`), `5-fold StratifiedKFold` evaluation, and comparison used only `X_train` (`17,856`) and `X_val` (`4,464`) inside the `22,320` development pool. Zero rows from the `5,581`-row previously inspected v1 test split were touched.

---

## 1. Benchmark Results Across 7 Model Families

![Phase 4 Model Comparison](../reports/figures/fig08_model_benchmark_comparison.png)

### 1.1 Five-Fold Train CV & Validation Metrics (`feature_mode="v2"`)

| Rank (CV) | Model (Tuned) | Family | 5-Fold CV ROC-AUC (± SD) | Overfit Gap | CV PR-AUC | CV Log Loss | Val ROC-AUC | Val PR-AUC | Val Acc. | Val Bal. Acc. | Val F1 | Val Log Loss | Val Brier | Fit Time |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `XGBoost` | Gradient Boosting | **`0.87469`** `±0.00599` | `0.01242` | **`0.90107`** | **`0.43533`** | **`0.87646`** | **`0.90564`** | **`0.79951`** | **`0.78718`** | **`0.83386`** | **`0.43294`** | **`0.13979`** | `1.15s` |
| 2 | `HistGradientBoosting` | Gradient Boosting | `0.87356` `±0.00605` | `0.01233` | `0.89996` | `0.43735` | `0.87622` | `0.90540` | `0.79615` | `0.78399` | `0.83086` | `0.43318` | `0.13979` | `1.13s` |
| 3 | `LinearSVM_Calibrated` | Margin (SVM) | `0.87343` `±0.00538` | `0.00139` | `0.89967` | `0.43721` | `0.87580` | `0.90528` | `0.79525` | `0.78386` | `0.82948` | `0.43341` | `0.14024` | `0.49s` |
| **4** | **`LogisticRegression`** | **Linear (GLM)** | **`0.87343`** `±0.00540` | **`0.00137`** | `0.89969` | `0.43732` | **`0.87594`** | **`0.90546`** | `0.79592` | `0.78467` | `0.82994` | `0.43337` | `0.14020` | **`0.37s`** |
| 5 | `RandomForest` | Bagged Ensemble | `0.86816` `±0.00447` | `0.05165` | `0.89605` | `0.44808` | `0.87287` | `0.90410` | `0.79727` | `0.78471` | `0.83213` | `0.44211` | `0.14256` | `6.00s` |
| 6 | `DecisionTree` | Single Tree | `0.84535` `±0.00458` | `0.01781` | `0.86837` | `0.47848` | `0.85005` | `0.87642` | `0.78159` | `0.76879` | `0.81894` | `0.47218` | `0.15327` | `0.29s` |
| 7 | `DummyClassifier` | Sanity Floor | `0.50000` `±0.00000` | `0.00000` | `0.58546` | `0.67847` | `0.50000` | `0.58557` | `0.58557` | `0.50000` | `0.73863` | `0.67843` | `0.24268` | `0.22s` |

All exact 10-metric CV & Validation figures are archived in `artifacts/v2_candidates/phase4_benchmark_summary.json`.

### 1.2 Tuned Hyperparameters & SVM Compute Decision
- **XGBoost:** `subsample=0.75, reg_lambda=1.0, n_estimators=150, min_child_weight=3, max_depth=3, learning_rate=0.08, colsample_bytree=1.0`
- **HistGradientBoosting:** `min_samples_leaf=35, max_iter=150, max_depth=3, learning_rate=0.1, l2_regularization=2.0`
- **LinearSVM_Calibrated:** `CalibratedClassifierCV(LinearSVC(C=0.005, dual="auto"), cv=3, method="sigmoid")`
- **LogisticRegression:** `penalty="l2", C=0.03, solver="liblinear"`
- **RandomForest:** `n_estimators=150, min_samples_leaf=10, max_features=0.3, max_depth=12`
- **DecisionTree:** `max_depth=7, min_samples_leaf=50, ccp_alpha=0.0002`
- **Why LinearSVM instead of RBF SVC:** Profiling a single fit of kernel RBF `SVC(probability=True)` on `17,856 × 54` exceeded `180s` (`>15 min` for 5-fold CV + tuning). `CalibratedClassifierCV(LinearSVC)` (`0.49s/fit`) provides exact large-margin SVM comparison at realistic compute cost.

---

## 2. ROC, Precision-Recall & Generalization Stability Analysis

![Validation ROC and PR Curves](../reports/figures/fig09_model_roc_pr_curves.png)
![Overfit Gap vs Discrimination and Efficiency](../reports/figures/fig10_model_cv_stability_vs_overfit.png)

1. **Virtually identical top-tier frontier (`ROC-AUC ≈ 0.876`, `PR-AUC ≈ 0.905`):** Overlaid validation curves for `XGBoost`, `HistGradientBoosting`, `LogisticRegression`, and `LinearSVM_Calibrated` sit nearly on top of each other (`val ROC-AUC` span `0.87580` to `0.87646`, `0.00066` total spread).
2. **Additive Log-Odds Explain Why Linear Models Match Gradient Boosters:** Because Phase 2 established zero practically significant interactions (`delta_AUC = +0.00024`) and Phase 3 converted non-monotonic `Sleep Duration` and `Dietary Habits` into explicit one-hot categories, depth-3 boosted trees capture almost nothing beyond the linear additive boundary.
3. **v2 vs. v1 Feature Improvement (`LogisticRegression`):** Updating `feature_mode="v1"` (`0.87270` CV ROC-AUC) to `feature_mode="v2"` raises 5-fold Train CV ROC-AUC to **`0.87343`** (`+0.00073`) while eliminating rank-2 feature collinearity.

---

## 3. Practical Model Selection Decision (Subject to Phase 5 Calibration Check)

- **Selected Primary Candidate:** **`LogisticRegression (v2, L2, C=0.03)`**
- **Primary Tree Challenger Carried Into Phase 5:** **`XGBoost (v2, max_depth=3, n_estimators=150)`**

**Rationale:**
- `XGBoost` gains only **`+0.00052` validation ROC-AUC** (`0.87646` vs. `0.87594`) and **`-0.00043` Log Loss** (`0.43294` vs. `0.43337`) over `LogisticRegression` — less than one-tenth of a single CV fold standard deviation (`±0.00540`).
- `LogisticRegression` achieves an overfit gap **`9×` smaller** (`0.00137` vs. `0.01242`), trains in **`0.37s`** (`3×` faster than XGBoost, `16×` faster than RandomForest), avoids tree-leaf step discontinuities, and supports **exact additive log-odds explanations (`error < 1e-12`)**.
- Both **`LogisticRegression_v2`** and **`XGBoost_v2`** advance to **Phase 5** (`notebooks/05_model_reliability.ipynb`) to verify whether probability calibration or subgroup stability favors either model before locking the production artifact.
