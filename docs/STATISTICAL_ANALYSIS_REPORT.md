# WellScope 2.0 — Phase 2: Advanced EDA & Statistical Analysis Report

**Source Notebook:** [02_advanced_eda.ipynb](../notebooks/02_advanced_eda.ipynb)  
**Builds On:** [EDA_REPORT.md](EDA_REPORT.md) (v1 baseline summaries & `H1`–`H12`) and [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md)  
**Analytical Partition:** Strictly **`22,320` development records** (`17,856` Train + `4,464` Val; **`0`** overlap with the previously exposed `5,581`-row v1 test partition)

> [!CAUTION]
> **Cross-Sectional & Non-Causal Disclaimer:** All statistics, correlations, odds ratios, and likelihood-ratio tests below quantify **cross-sectional associations** in self-reported survey data (`n = 22,320`). None of these findings prove causal directionality or longitudinal clinical risk.

---

## 1. Executive Summary & What Changed Beyond v1 EDA

Whereas [EDA_REPORT.md](EDA_REPORT.md) reported univariate summaries and pairwise tests (`H1`–`H12`) on all `27,901` rows, this WellScope 2.0 upgrade isolates strictly the **`22,320` development records** (`58.55%` positive rate, `13,068 / 22,320`) and investigates **confounding, non-linear functional forms, cross-domain predictor relationships, adjusted multivariable odds ratios, statistical interactions (`A1`–`A14`), and practical vs. statistical significance**:

1. **Age Confounding & Degree-Tier Simpson's Reversal:** Unadjusted, `Class 12` appears highest-risk (`70.84%` depression) compared to `Undergraduate` (`56.45%`), `Postgraduate` (`53.59%`), and `Doctorate` (`52.27%`). After adjusting simultaneously for `Age` (`OR = 0.558` per `+5` years, 95% CI `[0.533, 0.584]`), higher degree tiers actually show **higher adjusted conditional odds** than `Class 12` (`Undergraduate OR = 1.234`, `Postgraduate OR = 1.236`, `Doctorate OR = 1.328`).
2. **Additive Log-Odds vs. Tested Interactions:** Across `5` tested multiplicative interactions (`A10`–`A14`), `4` were null even before practical filtering (`p_BH = 0.166` to `0.999`), and only `Academic Pressure × Study Satisfaction` (`A11`, `p_BH = 7.48e-7`, `OR_int = 0.954`) was statistically significant. Yet adding all `5` interaction terms to 5-fold stratified development CV raised ROC-AUC by only **`+0.00024`** (`0.87341 ± 0.00510` → `0.87365 ± 0.00495`) and changed LogLoss by `-0.00026` — proving the relationship is overwhelmingly **additive on the log-odds scale** despite large-sample `n = 22,253` p-values.
3. **Statistically Confirmed Non-Linearity (`Sleep Duration`, `Work/Study Hours`):** Likelihood-ratio tests (`LRT`) reject linear encoding for both `Sleep Duration` (`A6`: `LR = 74.81`, `p_BH = 1.60e-16`) and `Work/Study Hours` (`A8`: `LR = 58.40`, `p_BH = 3.22e-8`, `delta_AUC = +0.00360`), motivating Phase 3 representation tests.

---

## 2. Cross-Domain Predictor Relationship Network (`Dev Pool`)

![Predictor Relationship Matrix](../reports/figures/fig01_dev_feature_relationship_matrix.png)

Across `55` pairwise Spearman tests (`BH-adjusted`, `n = 22,283` to `22,318`), most predictors are weakly coupled outside `Age` and `Degree` level, confirming low predictor-to-predictor confounding among core behavioral inputs while revealing secondary lifestyle clusters:

| Pair (`feature_1` × `feature_2`) | $n$ | Spearman $\rho$ | 95% CI | Raw $p$ | BH Adj. $p$ | Interpretation |
|---|---:|---:|---|---:|---:|---|
| `Age` × `Degree_Ord` | `22,290` | `+0.5449` | `[+0.5350, +0.5547]` | `< 1e-300` | `< 1e-300` | Expected structural cohort progression |
| `Academic_Pressure` × `Financial_Stress` | `22,311` | `+0.1531` | `[+0.1402, +0.1660]` | `4.14e-117` | `1.14e-115` | Modest stress co-occurrence |
| `Academic_Pressure` × `Study_Satisfaction` | `22,310` | `-0.1162` | `[-0.1291, -0.1031]` | `7.23e-68` | `1.33e-66` | Higher pressure mildly linked to lower satisfaction |
| `Age` × `Financial_Stress` | `22,318` | `-0.0960` | `[-0.1091, -0.0830]` | `6.76e-47` | `9.29e-46` | Younger cohorts report slightly higher financial stress |
| `Academic_Pressure` × `Work_Study_Hours` | `22,313` | `+0.0947` | `[+0.0816, +0.1077]` | `1.41e-45` | `1.56e-44` | Tiny positive workload link |
| `Academic_Pressure` × `Diet_Ord` | `22,305` | `-0.0921` | `[-0.1051, -0.0790]` | `3.43e-43` | `3.14e-42` | Higher stress mildly coincides with poorer diet |
| `Financial_Stress` × `Diet_Ord` | `22,310` | `-0.0896` | `[-0.1026, -0.0765]` | `5.48e-41` | `4.31e-40` | Financial stress mildly coincides with poorer diet |
| `Age` × `Academic_Pressure` | `22,313` | `-0.0801` | `[-0.0931, -0.0670]` | `4.58e-33` | `3.15e-32` | Younger respondents report slightly more pressure |

---

## 3. Non-Linear & Non-Monotonic Risk Shapes (`95% Wilson CIs`)

![Functional Risk Shapes](../reports/figures/fig02_dev_nonlinear_dose_response.png)

Using Wilson 95% confidence intervals strictly on the `22,320` development records:
- **`Academic Pressure (1→5)` & `Financial Stress (1→5)`:** Steep, smooth monotonic gradients (`fig02` top left & top center).
- **`Sleep Duration`:** Confirmed non-monotonic bump between `5-6 hours` and `7-8 hours` (`LRT A6`: `LR = 74.81`, `df = 2`, `p_BH = 1.60e-16`), making continuous `sleep_hours_approx` misspecify mid-range risk.
- **`Work/Study Hours (0→12h)`:** Rises steadily from `34.62%` (`95% CI [32.13%, 37.21%]`, `n=1,343` at `0h`) to a peak at **`70.31%`** (`[68.74%, 71.83%]`, `n=3,358` at `10h`), then flattens slightly at `11h` (`67.48%`, `[65.55%, 69.36%]`, `n=2,325`) and `12h` (`68.50%`, `[66.67%, 70.28%]`, `n=2,543`). Categorical vs. linear `LRT A8` confirms non-linearity (`LR = 58.40`, `p_BH = 3.22e-8`, `delta_AUC = +0.00360`).
- **`CGPA` Deciles (`D1–D10`):** Remains compressed between `55.03%` and `63.76%` with minimal gradient across performance deciles.

---

## 4. Subgroup Deep Dive: Age Confounding, `Class 12` Split & `City` Heterogeneity

![Age Degree Stratification](../reports/figures/fig03_dev_age_degree_stratification.png)

### 4.1 Within-Degree-Tier Age Gradient (Addressing Confounding)
The negative age correlation (`ρ = -0.23` overall) persists **inside every individual degree tier**, meaning `Age` is not merely a proxy for `Degree`:

| Degree Tier | $n$ (Dev) | Mean Age | Depression % (`95% Wilson CI`) | Within-Tier `Age` vs. `Depression` ($\rho$) | Within-Tier Raw $p$ | Within-Tier `Age` vs. `Acad. Pressure` ($\rho$) |
|---|---:|---:|---|---:|---:|---:|
| `Class 12` | `4,808` | `20.14` | `70.84%` `[69.54%, 72.11%]` | `-0.0988` | `6.62e-12` | `-0.0531` |
| `Undergraduate` | `10,096` | `26.95` | `56.45%` `[55.48%, 57.41%]` | `-0.1973` | `3.96e-89` | `-0.0237` |
| `Postgraduate` | `6,481` | `27.82` | `53.59%` `[52.37%, 54.80%]` | `-0.2023` | `8.45e-61` | `-0.0248` |
| `Doctorate` | `905` | `29.54` | `52.27%` `[49.01%, 55.50%]` | `-0.1626` | `8.83e-07` | `-0.1399` |

### 4.2 Phase 1 Follow-Up: `Class 12` With `Age >= 25` & `City` Spread
- **`Class 12` Subgroup (`n = 4,808` dev):** Respondents with `Age < 25` (`n = 4,439`) report **`72.45%`** (`[71.12%, 73.74%]`), whereas mature respondents reporting `Degree == 'Class 12'` and `Age >= 25` (`n = 369`) report **`51.49%`** (`[46.40%, 56.55%]`) — `χ² = 71.43`, `V = 0.1219`, `p_BH = 1.00e-16` (`A9`). Thus, older respondents reporting `Class 12` follow mature-student prevalence rates rather than teen `Class 12` rates.
- **`City` Heterogeneity (`A5`):** Across `30` major dev cities (`n >= 100` each) plus pooled rare cities, depression prevalence spans `52.21%` (`Nashik`, `[47.61%, 56.78%]`, `n=452`) to `66.13%` (`Hyderabad`, `[63.24%, 68.92%]`, `n=1,063`). While statistically heterogeneous (`χ² = 121.06`, `df = 30`, `p_BH = 1.58e-12`), **Cramér's `V = 0.0736`** indicates weak geographic signal.

---

## 5. Confirmatory Hypothesis Suite `A1`–`A14` (`Dev Pool`, BH-Adjusted)

All `14` new Phase 2 hypotheses were tested simultaneously with Benjamini–Hochberg FDR correction:

| ID | Hypothesis (Dev Set) | Test | $n$ | Statistic | Effect Size / Delta | Raw $p$ | BH Adj. $p$ | Reject $H_0$ | Practical vs. Statistical Interpretation |
|:-:|---|---|---:|---|---|---:|---:|:-:|---|
| **A1** | `Age` vs. `Academic Pressure` | Spearman $\rho$ | `22,313` | `rho=-0.0801` | `[-0.0931, -0.0670]` | `4.58e-33` | `2.14e-32` | Yes | Very small inverse stress link |
| **A2** | `Age` vs. `Financial Stress` | Spearman $\rho$ | `22,318` | `rho=-0.0960` | `[-0.1091, -0.0830]` | `6.76e-47` | `4.73e-46` | Yes | Very small inverse financial link |
| **A3** | `Dietary Habits` vs. `Sleep Duration` | Chi-square (`df=6`) | `22,297` | `chi2=14.89` | `V=0.0183` `[0.0129, 0.0297]` | `0.0211` | `0.0296` | Yes | Practically independent (`V < 0.02`) |
| **A4** | `Academic Pressure` vs. `Study Satisfaction` | Spearman $\rho$ | `22,310` | `rho=-0.1162` | `[-0.1291, -0.1031]` | `7.23e-68` | `1.01e-66` | Yes | Small inverse association |
| **A5** | `City_Group` vs. `Depression` | Chi-square (`df=30`) | `22,320` | `chi2=121.06` | `V=0.0736` `[0.0709, 0.0944]` | `6.77e-13` | `1.58e-12` | Yes | Weak geographic heterogeneity |
| **A6** | `Sleep Duration`: Categorical vs. Linear | LRT (`df=2`) | `22,305` | `LR=74.81` | `dLoss=0.00168` | `5.70e-17` | `1.60e-16` | Yes | Refutes linearity (`5-6h` < `7-8h`) |
| **A7** | `Age` Quadratic (`Age^2`) vs. Linear | LRT (`df=1`) | `22,320` | `LR=48.60` | `dAUC=+0.00000` | `3.14e-12` | `6.29e-12` | Yes | Minor tail curvature; 0 AUC gain alone |
| **A8** | `Work/Study Hours`: Categorical vs. Linear | LRT (`df=11`) | `22,320` | `LR=58.40` | `dAUC=+0.00360` | `1.84e-08` | `3.22e-08` | Yes | Refutes linearity (`0h` & `10-12h` plateau) |
| **A9** | `Class 12`: `Age >= 25` vs. `Age < 25` | Chi-square (`df=1`) | `4,808` | `chi2=71.43` | `V=0.1219` | `2.87e-17` | `1.00e-16` | Yes | `-20.96` pp gap (`51.49%` vs. `72.45%`) |
| **A10** | `Academic Pressure × Financial Stress` | LRT Int. (`df=1`) | `22,253` | `LR=0.07` | `OR_int=0.997` (`dAUC~0`) | `0.7905` | `0.8513` | **No** | Purely additive on log-odds scale |
| **A11** | `Academic Pressure × Study Satisfaction` | LRT Int. (`df=1`) | `22,253` | `LR=25.34` | `OR_int=0.954` (`dR2=0.00084`, `dAUC=+0.00078`) | `4.81e-07` | `7.48e-07` | Yes | Tiny buffering (`dAUC < 0.002`) |
| **A12** | `Academic Pressure × Short Sleep (<5h)` | LRT Int. (`df=1`) | `22,253` | `LR=1.79` | `OR_int=1.039` (`dR2=0.00006`) | `0.1810` | `0.2112` | **No** | Additive on log-odds scale |
| **A13** | `Unhealthy Diet Score × Short Sleep` | LRT Int. (`df=1`) | `22,253` | `LR=2.28` | `OR_int=1.061` (`dR2=0.00008`) | `0.1307` | `0.1664` | **No** | Additive lifestyle risks |
| **A14** | `Male Gender × Academic Pressure` | LRT Int. (`df=1`) | `22,253` | `LR=0.00` | `OR_int=1.000` (`dR2=0.00000`) | `0.9988` | `0.9988` | **No** | Zero stress-sensitivity gender difference |

---

## 6. Multivariable Adjusted Odds Ratios & Interaction Checks

![Adjusted Odds Ratios Forest Plot](../reports/figures/fig04_dev_adjusted_odds_ratios.png)

Fitting an unpenalized multivariable logistic model simultaneously on clean complete ordered dev cases (`n = 22,253`) isolates each factor's **conditional** association holding all other variables fixed:

| Predictor | Adjusted OR | 95% Wald CI | BH Adj. $p$ | Practical Reading |
|---|---:|---|---:|---|
| `Diet: Unhealthy (vs Healthy)` | **`2.945`** | `[2.694, 3.219]` | `2.19e-124` | Largest categorical contrast |
| `Academic_Pressure (+1 pt)` | **`2.360`** | `[2.292, 2.429]` | `< 1e-300` | Dominant ordinal risk driver (`+1 pt` >2.3× odds) |
| `Financial_Stress (+1 pt)` | **`1.782`** | `[1.737, 1.829]` | `< 1e-300` | Second largest ordinal driver |
| `Diet: Moderate (vs Healthy)` | **`1.680`** | `[1.540, 1.833]` | `3.70e-31` | Dose-graded diet gradient |
| `Sleep: <5h (vs 7-8h)` | **`1.351`** | `[1.229, 1.485]` | `8.04e-10` | Elevated odds relative to `7-8h` |
| `Degree: Doctorate (vs Class 12)` | **`1.328`** | `[1.079, 1.634]` | `8.42e-03` | Direction reverses vs. crude rate after `Age` control |
| `Family_History: Yes` | **`1.307`** | `[1.218, 1.402]` | `1.63e-13` | Modest persistent background risk |
| `Degree: Postgraduate (vs Class 12)` | **`1.236`** | `[1.092, 1.399]` | `1.01e-03` | Higher adjusted odds than `Class 12` at fixed `Age` |
| `Degree: Undergraduate (vs Class 12)` | **`1.234`** | `[1.101, 1.382]` | `3.87e-04` | Higher adjusted odds than `Class 12` at fixed `Age` |
| `Work_Study_Hours (+1 hr)` | **`1.127`** | `[1.117, 1.138]` | `7.54e-132` | Consistent incremental workload association |
| `CGPA (+1 pt)` | **`1.054`** | `[1.029, 1.079]` | `2.80e-05` | Statistically significant, clinically negligible |
| `Gender: Male` | **`0.998`** | `[0.929, 1.071]` | `0.9462` | Null conditional difference |
| `Sleep: 5-6h (vs 7-8h)` | **`0.931`** | `[0.843, 1.029]` | `0.1740` | Confirms `5-6h` is not worse than `7-8h` in this data |
| `Study_Satisfaction (+1 pt)` | **`0.800`** | `[0.780, 0.822]` | `7.34e-62` | Consistent protective association |
| `Sleep: >8h (vs 7-8h)` | **`0.691`** | `[0.625, 0.765]` | `1.30e-12` | Lowest-risk sleep group (`-31%` adjusted odds vs `7-8h`) |
| `Age (+5 yrs)` | **`0.558`** | `[0.533, 0.584]` | `3.34e-133` | Strongest protective demographic factor (`-44%` odds / 5 yrs) |

### Interaction Visualization & Out-of-Fold Practical Check

![Multivariate Interaction Checks](../reports/figures/fig05_dev_interaction_surfaces.png)

- **5-Fold Stratified Dev CV (`n = 22,253`):**
  - Additive Main Effects Model: **`ROC-AUC = 0.87341 ± 0.00510`**, `LogLoss = 0.43716`
  - Model + All 5 Interaction Terms: **`ROC-AUC = 0.87365 ± 0.00495`**, `LogLoss = 0.43690`
  - **Net Gain:** `delta_AUC = +0.00024` (`< 5%` of fold SD) and `delta_LogLoss = -0.00026`.
- **Key Takeaway:** Visually, `Academic Pressure × Financial Stress` flattens near `95%` at high values due to **probability ceiling compression**, NOT negative synergy; on the natural log-odds scale the additive logit sum captures virtually all predictive signal (`A10` `p_BH = 0.8513`).

---

## 7. Limitations & Modeling Guidance for Phase 3

1. **Cross-Sectional Confounding & Reverse Causality:** Unhealthy eating (`OR = 2.95`), low study satisfaction (`OR = 0.80`), and short sleep (`OR = 1.35`) can reflect ongoing depressive symptoms just as easily as contributing stressors; `OR`s measure association strength, never intervention efficacy.
2. **Sample-Size Inflation of Negligible Effects:** At `n ≈ 22,300`, effects as tiny as `V = 0.018` (`Dietary Habits × Sleep`) or `OR_int = 0.954` (`delta_AUC = +0.00024`) yield tiny p-values without practical predictive lift.
3. **Actionable Phase 3 Hypotheses:**
   - Test **categorical `Sleep Duration` one-hot encoding** vs. `sleep_hours_approx` (`A6` `p_BH = 1.60e-16`).
   - Test **non-linear / spline / categorical `Work/Study Hours`** (`A8` `delta_AUC = +0.00360`) and tree models vs. linear models.
   - Test **ablation without redundant exact sums** (`combined_stress_index`, `pressure_satisfaction_gap`) since main effects are already strongly additive on log-odds.
