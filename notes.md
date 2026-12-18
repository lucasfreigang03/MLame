
Problems:
- cohort A >> cohort B
- many missing values for gene, time_since_intake_on, time_since_intake_off, on, off
  - fill `gene` randomly based on mean occurence (partitioned by cohort)?
  - try looking if close records could be grouped (for instance 30971 and 30972 that have just 4 months difference)
  - split before and after ledd: one is expected to have no `on` before it
  - model `age_at_diagnosis` from progression of `off`
- does not seem like there is any strong outliers, only some high values for on and off, but no single outliers but rather continous
- `X_test` differs from `X_train`: extra column `time_since_diagnosis`, and missing `age_at_diagnosis` values are already filled with one constant (the mean) → see step 0 of the imputation plan in the notebook

Next steps:
- One hot encode categorical variables
- strategys for imputing missing data
- Predict score as a function of time
- Split datasets, regularize
- Imputation: see "Imputation plan" in the notebook (section "Fill Nan")

## Validation
- The test set contains only new patients (0 of the 2,988 test patients are in train) → always use `GroupKFold(n_splits=5)` with `groups=X_train["patient_id"]`. Plain `KFold` puts visits of the same patient into train and validation → scores look too good.
- Evaluate the baseline the same way: fit `b0` / `slope` on the train folds, RMSE on the validation fold.
- Everything learned from data (imputation values, scaler, encoder) is fitted inside each fold → `Pipeline`, or `impute(X, stats)` with `stats` from the train fold.

## Features per patient
Rows are visits sorted by age, 4–12 per patient (also in the test set, which contains all visits of each test patient) → use the patient's other visits:
- `visit_number` (`groupby("patient_id").cumcount()`), `n_visits`, `time_since_first_visit` (`age` − first `age`)
- `off_first`: OFF score at the first visit with a measured `off`
- `off_slope`: the patient's own slope of `off` over `age` (linear fit per patient, measured values only)
- Lag/lead: `off_prev`, `off_next` (`groupby("patient_id")["off"].shift(1)` / `.shift(-1)`); corr(target, next `off`) = 0.86
- Patient mean / max of `on`, `off`, `ledd`
- Compute them from measured values where possible and keep the missing indicators, so imputed values don't dominate.

## Outliers
- Don't remove anything: the IQR "outliers" are real patients (early/late onset, age 16.5–103.3, high LEDD after a long disease duration); the values are continuous.
- Notebook: shorten the IQR part to the loop + this conclusion.

## Models (step by step, compare via GroupKFold CV-RMSE)
1. Baseline (`b0 + slope × time_since_diagnosis`) → reference value
2. `Ridge` with scaling + one-hot + imputed features + indicators + patient features; tune `alpha`
3. `HistGradientBoostingRegressor`: handles NaN by itself → compare raw vs. imputed data to see whether the imputation pays off; tune `max_depth`, `learning_rate`, `max_iter`
4. Optional: other boosting libraries (LightGBM / XGBoost) or averaging Ridge + boosting

## Cleanup
- Remove unused imports or start using them (`LinearRegression`, `StandardScaler`, `SimpleImputer`, `make_pipeline`, `cross_val_score`)
- Use `SEED` (`random_state=SEED`) in the models
- Don't use `Index` / `patient_id` as features (`patient_id` only as CV groups)
- Replace the median-fill cell with the imputation plan
- Before committing: Restart & Run All

## Quick experiments (5-fold GroupKFold, untuned, one seed)
| Model | CV-RMSE |
|---|---|
| Baseline formula | 17.65 |
| Always predict the mean of y | 16.51 |
| HGB, current visit only | 7.30 |
| HGB + all visits of the patient as columns (±11) + patient summaries | 3.51 |
| Small transformer, no time bias | 3.20 |
| Small transformer with time bias | 3.11 |
| Average 0.5 · transformer + 0.5 · HGB | 3.04 |

→ The other visits of a patient halve the error. The transformer is the best single model; the average of both is better than each alone.

## Recommended next steps (in this order)
1. **Imputation function** following the plan in the notebook (incl. step 0 for `X_test`) + the checks of step 7.
2. **CV setup**: `GroupKFold(n_splits=5)` on `patient_id`; compute the baseline per fold as reference (≈ 17.6).
3. **Patient context features** (only from `X`):
   - first ±1 neighbouring visits (`off`, `on`, `ledd` + time gap to that visit) and the patient summaries
   - then all visits as columns (±11) → this was the best HGB variant
4. **HGB** on these features (target ≈ 3.5), then tune `max_iter`, `learning_rate`, `max_leaf_nodes` with GroupKFold.
5. **Ridge** as a simple comparison (needs imputed + scaled + one-hot features).
6. **Transformer** (PyTorch, setup that reached 3.11):
   - one sequence per patient (max. 12 visits), pad shorter ones + padding mask
   - token = visit features (scaled with train-fold mean/std, NaN → 0) + missing indicators + static features (`sexM`, `cohort`, `gene`)
   - time: embedding of the time since the first visit (sin/cos with several periods) + an attention penalty that grows with the time gap |Δt| between two visits (learned per head) → improved 3.20 → 3.11
   - no causal mask (every visit sees all visits of the patient)
   - loss: MSE per visit, only on real (not padded) visits; scale the target with train-fold mean/std
   - size: 3 layers, 4 heads, d_model 64, dropout 0.1
   - training: AdamW (lr 1e-3, weight decay 0.01), batch 128 patients, cosine LR schedule, early stopping (patience 20) on 10 % of the train-fold patients (never on the validation fold) → 70–115 epochs, 1–2 min per fold on CPU
7. **Seed ensemble**: train the transformer with 3–5 seeds and average the predictions.
8. **Combine transformer + HGB**: start with 0.5 / 0.5; choose the weight on separate data, not on the folds you report.
9. **Final submission**:
   - check the challenge rules: may the model use *later* visits of a patient?
   - train on the full `X_train`, predict `X_test` (step 0 of the imputation plan!)
   - format like `data/y_pred_random_obUqjcJ.csv`: columns `Index,target`, same row order as `X_test`

For Gaia dumbass: higher motor score = you move less
Still for Gaia: I think we use the k-folds Cross-Validation (split the data into 5 and train the model with 4/5 of it to then validate it with the remaining 1/5, that is the validation set)

**Transformers explanation**

### 1. From rows to sequences
In the dataset, each row represents a visit. But the Transformer’s attention needs to compare visits belonging to the same patient. So the rows must be grouped into a matrix for each patient: one row per visit and one column per feature.
The data shape becomes `(B, T, C)`:

- **B**: patients in the batch; here, 6,971.
- **T**: visits per patient; each sequence is padded to 12 visits, the maximum length.
- **C**: features per visit; here, 22 after `impute`.

### 2. The example with two patients
Patient 7 has three visits, with `off` values of `20, 25, 30`; patient 9 has two, with values `40, 44`. To make a rectangular matrix, zeros are added where visits are missing:
```
patient 7: [20, 25, 30, 0]
patient 9: [40, 44,  0, 0]
```
The row number identifies the patient in the matrix; the position in that row identifies the visit. The corresponding original rows are `[0, 0, 0, 1, 1]`, and the visit numbers are `[0, 1, 2, 0, 1]`.

### 3. Why a mask is needed
It’s not enough to fill missing visits with `0` and tell the model to ignore zeros: zero can be a real value. For example, a visit can genuinely have `off = 0`; after scaling, zero can also represent an average value. The *mask* distinguishes real visits from the positions added to complete the matrix:
```
patient 7: [1, 1, 1, 0]
patient 9: [1, 1, 0, 0]
```
- `1`: real visit.
- `0`: padding position, meaning the visit does not exist.
The mask is used in two places: to make the Transformer ignore padded positions during attention, and to exclude them from the loss calculation.
