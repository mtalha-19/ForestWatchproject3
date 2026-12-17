# ForestWatch Project 2 – ML Problem Definition

**Owner:** Person 1 (Data and Problem Definition)
**Code:** `src/ml/data.py` · **Tests:** `tests/test_ml_data.py`

## 1. Problem

We want to predict whether a NASA FIRMS satellite fire detection over Australia is a
**high-intensity fire**. This is a binary classification problem built on the cleaned
fire detections table produced in Project 1.

## 2. Target

- `y = 1` if `frp >= thr`, otherwise `y = 0`.
- `thr` is the **75th percentile of `frp` in the training set only**.
- As a result, roughly 25% of rows are class 1 and 75% are class 0.

**Why the threshold comes from training rows only:** if test rows helped decide the
threshold, information from the test set would leak into how the target itself is
defined. The test set must stay completely unseen until the final evaluation, so we
split first and compute the threshold second.

## 3. Features

| Type | Columns |
|------|---------|
| Numeric | `latitude`, `longitude`, `scan`, `track`, `month`, `hour` |
| Categorical | `daynight`, `confidence_class` |

Derived columns, built in `prepare_data()` because the Project 1 `fire_alerts` table
stores them differently:

- `acq_datetime` = `acq_date` + `acq_time` (FIRMS gives time as HHMM in UTC, e.g. `342` = 03:42).
- `month` and `hour` come from `acq_datetime`.
- `confidence_class` comes from the FIRMS `confidence` column: VIIRS values `l / n / h`
  become `low / nominal / high` (numeric MODIS values are binned at 30 and 80).

### Excluded: brightness columns (`bright_ti4`, `bright_ti5`)

Brightness temperature and fire radiative power are measured from the same thermal
signal, so they move almost together. If the model received brightness, it would in
effect be looking at the answer and would score unrealistically well. In our VIIRS
data these columns are called `bright_ti4` and `bright_ti5` (the generic names in the
project brief are `brightness` and `brightness_2`). A model like
that tells us nothing useful, so both brightness columns are left out to prevent
target leakage. `frp` itself is used only to build `y` and is never a feature.

## 4. Cleaning

1. **Duplicates removed before the split**, using the keys `latitude`, `longitude`,
   `acq_datetime`. About 500 duplicate rows were reported in Project 1. If the same
   detection appeared in both train and test, the model would be tested on a row it
   had already memorised, which would inflate the score. The FIRMS insert in the ETL
   script has no `ON CONFLICT` rule, so repeated loads can create these duplicates.
2. Rows with missing `frp` (or an unreadable date/time) are dropped, because no target can be built for them.
3. Missing values in the categorical columns are kept as `NaN`, so Person 2's
   preprocessor can impute them inside the Pipeline.

## 5. Split

- Random split, 80% train / 20% test, `random_state=42`.
- Order: de-duplicate → split → compute threshold.
- All tuning (cross-validation) happens on the training set only. The test set is
  used once, at the end.

## 6. Metrics

Because the classes are imbalanced (about 75% class 0), a model that always predicts
0 would already reach about 75% accuracy. Accuracy alone is therefore misleading. We
report:

- **F1 score on the positive class** (high-intensity fires)
- **ROC-AUC**
- Confusion matrix, as supporting detail

## 7. Data hand-off (Checkpoint CP1)

`load_fire_data()` writes `data/processed/fires.csv`. This file is shared with Person 2
and Person 3 as a zip in the team chat, not through Git (the folder is git-ignored).

| Item | Value |
|------|-------|
| Rows after cleaning | _fill in_ |
| Duplicates removed | _fill in_ |
| Threshold `thr` (frp) | _fill in_ |
| Train / test shapes | _fill in_ |
| Positive rate train / test | _fill in_ |
| `daynight` values | _fill in (e.g. D, N)_ |

## 8. Preprocessing Pipeline (Person 2)

Numeric features are median-imputed and standardized; categorical features are
imputed with their most frequent value and one-hot encoded. These transformations
and the classifier are kept together in a scikit-learn Pipeline (`prep`, `model`),
so cross-validation fits preprocessing only on each training fold. Validation rows
do not contribute statistics to the fitted transformations, avoiding data leakage.
Unknown categories at prediction time are ignored by the encoder.
