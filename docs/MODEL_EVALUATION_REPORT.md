# WellScope 2.0 — Phase 5: Model Reliability, Calibration, Thresholding & Error Analysis

**Source Notebook:** [05_model_reliability.ipynb](../notebooks/05_model_reliability.ipynb)  
**Methodology & Leakage Lock:** All calibration comparisons, decision-threshold tuning (`0.30`–`0.70`), error profiling (`TP`/`TN`/`FP`/`FN`), and subgroup evaluations were performed **strictly on Development splits (`X_train` 5-fold CV/OOF, `n = 17,856`, and `X_val`, `n = 4,464`)**. The `5,581`-row **Previously Inspected v1 Holdout Split** was evaluated **only once at the end after locking all modeling, calibration, and threshold decisions**.

---

## 1. Probability Calibration Analysis (`Uncalibrated` vs. `Sigmoid` vs. `Isotonic`)

![Phase 5 Calibration Reliability](../reports/figures/fig11_calibration_reliability.png)

Calibrators were fit inside `X_train` using `5-fold StratifiedKFold` (`CalibratedClassifierCV`) and evaluated out-of-sample on `X_val` (`n = 4,464`):

| Model & Calibration Method | Val ROC-AUC | Val Log Loss | Val Brier Score | Val ECE (10-bin) | Cal. Slope | Cal. Intercept | Assessment |
|---|---:|---:|---:|---:|---:|---:|---|
| **`LogisticRegression_v2` (uncalibrated)** | `0.87594` | `0.43337` | `0.14020` | `0.01444` | `1.04527` | `-0.03008` | **Near-ideal natural calibration** |
| `LogisticRegression_v2` (sigmoid) | `0.87604` | `0.43311` | `0.14014` | `0.01125` | `1.02796` | `-0.02882` | Marginal `-0.00026` LogLoss diff (`~noise`) |
| `LogisticRegression_v2` (isotonic) | `0.87608` | `0.43407` | `0.14025` | `0.01406` | `0.99865` | `-0.02242` | Slightly overfits tails (`+0.00070` LogLoss) |
| `XGBoost_v2` (uncalibrated) | `0.87646` | `0.43294` | `0.13979` | `0.01313` | `1.05554` | `-0.02907` | Well-calibrated depth-3 logloss objective |
| `XGBoost_v2` (sigmoid) | `0.87721` | `0.43852` | `0.14071` | `0.03599` | `1.01904` | `-0.02258` | **Degrades ECE (`0.0131` → `0.0360`)** |
| `XGBoost_v2` (isotonic) | `0.87710` | `0.43139` | `0.13925` | `0.01213` | `1.00865` | `-0.01765` | Best XGBoost Brier (`-0.00054`) |

### Calibration Conclusion
Because `LogisticRegression_v2` optimizes log-likelihood natively and avoids severe probability distortion (`cal_slope = 1.045`, `ECE = 0.0144`, `Brier = 0.14020`), post-hoc Platt scaling (`LogLoss = 0.43311`, `Brier = 0.14014`) changes probabilities by `< 0.0003` LogLoss, while Isotonic regression slightly worsens LogLoss (`0.43407`). Retaining **uncalibrated L2 Logistic Regression** preserves exact linear log-odds interpretability (`error < 1e-12` in Phase 6) without sacrificing calibration reliability.

---

## 2. Decision Threshold Analysis (`0.30` – `0.70` on Validation & OOF)

![Phase 5 Threshold Trade-Off Curve](../reports/figures/fig12_threshold_tradeoff_curves.png)

| Threshold | Val Acc. | Val Bal. Acc. | Val Precision | Val Recall | Val Specificity | Val F1 | Train 5-Fold OOF F1 | `TN` | `FP` | `FN` | `TP` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.30` | `0.7641` | `0.7275` | `0.7322` | `0.9415` | `0.5135` | `0.8238` | `0.8280` | `950` | `900` | `153` | `2,461` |
| `0.35` | `0.7798` | `0.7506` | `0.7560` | `0.9212` | `0.5800` | `0.8305` | `0.8330` | `1,073` | `777` | `206` | `2,408` |
| **`0.40`** | **`0.7912`** | `0.7680` | `0.7765` | **`0.9036`** | `0.6324` | **`0.8352`** | `0.8357` | `1,170` | `680` | `252` | `2,362` |
| `0.45` | `0.7930` | `0.7757` | `0.7920` | `0.8768` | `0.6746` | `0.8322` | **`0.8364`** | `1,248` | `602` | `322` | `2,292` |
| `0.50` | `0.7959` | `0.7847` | `0.8104` | `0.8504` | `0.7189` | `0.8299` | `0.8330` | `1,330` | `520` | `391` | `2,223` |
| `0.55` | **`0.7986`** | **`0.7938`** | `0.8322` | `0.8217` | `0.7659` | `0.8269` | `0.8263` | `1,417` | `433` | `466` | `2,148` |
| `0.60` | `0.7908` | `0.7928` | `0.8494` | `0.7812` | `0.8043` | `0.8139` | `0.8170` | `1,488` | `362` | `572` | `2,042` |
| `0.65` | `0.7809` | `0.7885` | `0.8629` | `0.7441` | `0.8330` | `0.7991` | `0.8000` | `1,541` | `309` | `669` | `1,945` |
| `0.70` | `0.7684` | `0.7833` | `0.8835` | `0.6963` | `0.8703` | `0.7788` | `0.7760` | `1,610` | `240` | `794` | `1,820` |

### Selected Production Threshold (`0.40`) & Trade-Off Explanation
- **Choice:** `decision_threshold = 0.40` (vs. naive `0.50` default).
- **Why `0.40` fits educational screening:** It maximizes validation `F1` (`0.8352`) cleanly alongside OOF `F1` (`0.8357`, near OOF peak `0.8364` at `0.43`) while increasing Validation Recall from `85.04%` (`FN = 391`) to **`90.36%` (`FN = 252`)** — reducing missed self-reported elevated-risk cases by **`35.5%`** (`139` fewer false negatives in `4,464` validation records).
- **Explicit Trade-Off:** Lowering the threshold from `0.50` to `0.40` shifts Precision from `81.04%` to `77.65%` (`+160` false positives, lowering Specificity from `71.89%` to `63.24%` and Balanced Accuracy from `0.7847` to `0.7680`). For non-diagnostic educational self-reflection, false alarms are low-harm, whereas missing elevated distress is more undesirable.

---

## 3. Error Analysis (`X_val`, `n = 4,464`, Threshold = `0.40`)

![Confusion Matrix and Error Profiles](../reports/figures/fig13_val_confusion_and_errors.png)

| Outcome (`n = 4,464`) | Count (%) | Mean Academic Pressure | Mean Financial Stress | Mean Age | Mean Study Satisfaction | Mean Work/Study Hours | Mean `P(y=1)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`TN` (Correct Lower)** | `1,170` (`26.21%`) | `1.844` | `2.138` | `28.021` | `3.317` | `5.660` | `0.175` |
| **`FP` (False Positive)** | `680` (`15.23%`) | `3.251` | `3.181` | `25.924` | `3.010` | `7.329` | `0.640` |
| **`FN` (False Negative)** | `252` (`5.65%`) | `2.214` | `2.369` | `27.135` | `3.302` | `6.206` | `0.257` |
| **`TP` (Correct Elevated)** | `2,362` (`52.91%`) | `3.890` | `3.707` | `24.660` | `2.657` | `7.946` | `0.814` |

### Key Error Patterns
1. **False Positives (`15.23%`) resemble high-stress profiles (`mean AP = 3.25, FS = 3.18`)** who nonetheless reported `Depression = 0` — reflecting resilience factors unobserved in a 12-question survey (social support, coping habits, clinical buffer).
2. **False Negatives (`5.65%`) have low observed academic/financial stress (`mean AP = 2.21, FS = 2.37`)**, showing depressive symptoms associated with unmeasured non-academic causes (personal, interpersonal, or biological factors not in the questionnaire).
3. **Phase 1 Anomaly Subgroups:**
   - `Class 12 & Age >= 25` (`n = 60` val): `PosRate = 43.3%`, `Accuracy = 71.7%`, `Brier = 0.1569` — elevated uncertainty because mature age conflicts with typical `Class 12` patterns.
   - `Work/Study Hours == 0` (`n = 280` val): `PosRate = 31.4%`, `Accuracy = 80.4%`, `Brier = 0.1310` — well calibrated despite zero reported hours.

---

## 4. Subgroup Performance & Uncertainty (`X_val`, Threshold = `0.40`)

![Subgroup Accuracy and Discrimination](../reports/figures/fig14_subgroup_performance.png)

Across evaluated subgroups (`n >= 15`):
- **`Gender`:** Balanced performance — `Female` (`n=1,974`: `AUC = 0.8782`, `Acc = 79.43% [77.59%, 81.16%]`, `F1 = 0.8354`) vs. `Male` (`n=2,490`: `AUC = 0.8738`, `Acc = 78.88% [77.23%, 80.43%]`, `F1 = 0.8351`).
- **`Age Band`:** Discrimination holds (`AUC = 0.8638–0.8692`), while `30-34` (`n=1,169`, base rate `41.40%`) has lower precision (`0.6809`) at fixed `thr = 0.40` than `18-20` (`n=841`, base rate `72.89%`, precision `0.8258`).
- **`Degree Tier`:** Consistent ranking across `Undergraduate` (`n=2,138`, `AUC=0.8841`), `Class 12` (`n=932`, `AUC=0.8734`), `Postgraduate` (`n=1,294`, `AUC=0.8516`), and `Doctorate` (`n=92`, `AUC=0.8970`, wide accuracy CI `[73.60%, 89.00%]` due to small `n`).
- **`Academic Pressure = 1` (`n=763`, `18.6%` pos rate):** At fixed `thr = 0.40`, `Recall = 39.44%` (`Precision = 47.06%`) because most depressed students without elevated academic pressure score below `0.40` (`Brier = 0.1239`). No unsupported demographic fairness claims are made beyond reporting exact metrics and sample-size CIs.

---

## 5. Post-Lock Previously Inspected Holdout Check (`n = 5,581`)

> [!WARNING]
> Evaluated **once** strictly after locking `LogisticRegression_v2` (uncalibrated, `feature_mode="v2"`, `threshold = 0.40`) inside Development data. Because v1 previously inspected this `5,581`-row partition, these numbers serve solely as a transparent parity benchmark against v1 (`ROC-AUC 0.8665`, `F1 0.8278` at `0.50`).

| Partition | ROC-AUC | PR-AUC | Accuracy | Bal. Acc. | Precision | Recall | F1-Score | Log Loss | Brier | ECE (10) | `TN / FP / FN / TP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Development Validation (`n=4,464`, `thr=0.40`)** | `0.8759` | `0.9055` | `0.7912` | `0.7680` | `0.7765` | `0.9036` | `0.8352` | `0.4334` | `0.1402` | `0.0144` | `1,170 / 680 / 252 / 2,362` |
| **Previously Inspected v1 Holdout (`n=5,581`, `thr=0.40`)** | `0.8673` | `0.8949` | `0.7898` | `0.7677` | `0.7781` | `0.8969` | `0.8333` | `0.4476` | `0.1438` | `0.0089` | `1,477 / 836 / 337 / 2,931` |
| *Historical v1 Baseline (`n=5,581`, `v1`, `thr=0.50`)* | *0.8665* | *0.8942* | *0.7936* | *—* | *0.8094* | *0.8470* | *0.8278* | *—* | *—* | *—* | *1,661 / 652 / 500 / 2,768* |
