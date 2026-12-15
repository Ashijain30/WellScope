# Data Card — Student Depression Survey Dataset (`WellScope 2.0`)

## 1. Dataset Overview
- **Source File:** `data/raw/Student Depression Dataset.csv` *(immutable; excluded from Git via `.gitignore`)*
- **Origin:** Public Student Depression survey dataset (Kaggle Student Depression Dataset).
- **SHA-256 Checksum (Verified):** `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404`
- **Size:** `27,901` records × `18` columns (`2,807,716` bytes, `0` exact duplicates, `0` feature-only duplicates).
- **Target Label (`Depression`):** `58.55%` positive (`16,336` cases) vs. `41.45%` negative (`11,565` cases).

---

## 2. Schema Summary & Column Disposition

| Column | Type | Track A Status | Known Quality Findings |
|---|---|---|---|
| `id` | `int64` | **Excluded** | Row identifier (`r = 0.0037` on dev set) |
| `Work Pressure`, `Job Satisfaction`, `Profession` | `float/object` | **Excluded** | `>99.8%` constant (`0` / `'Student'`) in this cohort |
| `Have you ever had suicidal thoughts ?` | `object` (`Yes`/`No`) | **Excluded (Track A)** | Severe symptom overlap (`φ = 0.5454`, `79.00%` vs. `23.24%`); reserved strictly for historical Track B benchmark |
| `Gender` | `object` | **Kept (Nominal)** | `55.72%` Male / `44.28%` Female |
| `Age` | `float64` | **Kept (Numeric)** | `18–59` (`49` mature rows `Age >= 35`) |
| `City` | `object` | **Kept (Nominal)** | `52` unique labels; `26` rare/corrupted strings (`<10` rows) handled via `min_frequency=20` |
| `Academic Pressure`, `CGPA`, `Study Satisfaction` | `float64` | **Kept (Numeric)** | `14` total zero-sentinel (`0.0`) rows normalized to `NaN` inside pipeline before train-fold median imputation |
| `Work/Study Hours` | `float64` | **Kept (Numeric)** | `0–12` hrs/day (`1,700` rows at `0` hrs) |
| `Financial Stress` | `float64` | **Kept (Numeric)** | `1–5` scale; `3` explicit `NaN`s median-imputed per fold |
| `Sleep Duration` | `object` | **Kept (Nominal v2)** | `5` values (`<5h`, `5-6h`, `7-8h`, `>8h`, `18` `'Others'`); one-hot encoded in `v2` after Phase 2 LRT refuted linearity (`A6`) |
| `Dietary Habits` | `object` | **Kept (Nominal v2)** | `4` values (`Healthy`, `Moderate`, `Unhealthy`, `12` `'Others'`); one-hot encoded in `v2` |
| `Degree` | `object` | **Kept (`degree_tier`)** | `28` labels mapped cleanly to `Class 12`, `Undergraduate`, `Postgraduate`, `Doctorate`, `Other` (`461` `Class 12` rows report `Age >= 25`) |
| `Family History of Mental Illness` | `object` | **Kept (Binary Flag)** | `Yes` (`48.40%`) / `No` (`51.60%`) |

---

## 3. Limitations & Ethical Considerations
1. **Non-Representative Base Rate:** The `58.55%` positive depression rate and `63.28%` suicidal-thought rate reflect a high-prevalence sample and do not represent general student population prevalence.
2. **Cross-Sectional Self-Report:** Predictors and target were gathered at a single snapshot without verified clinical diagnoses or temporal ordering.
3. **Privacy Note:** Contains only anonymous survey demographics/ratings (`City`, `Age`, `Gender`); `prediction_history` only persists synthetic or user-entered session snapshots.
