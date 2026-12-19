# Project 3: PyTorch model for fire-intensity classification

## Problem
Predict whether a satellite fire detection (NASA FIRMS VIIRS, Australia) is high-intensity.
Target: y = 1 if frp >= thr, else 0, where thr is the 75th percentile of frp in the
training rows only (thr is about 10.3 MW). About 25% of rows are class 1, so accuracy alone
is misleading; we report F1 on the positive class and ROC-AUC.

## Data and split
- Source: the de-duplicated fire detections table (11,894 rows after removing 500 duplicates),
  loaded from data/processed/fires.csv through the Project 2 data layer.
- Random 80/20 split with random_state=42. The 20% test set (2,379 rows) is exactly the same
  as in Project 2, so the PyTorch model and the Random Forest are compared fairly.
- A validation set (20% of the training rows) is split off for early stopping and for Optuna.
  So: 7,612 train, 1,903 validation, 2,379 test rows.
- Split first, threshold second: the threshold uses training rows only.

## Features and leakage
Numeric: latitude, longitude, scan, track, month, hour. Categorical: daynight,
confidence_class. After imputation, scaling and one-hot encoding this gives 11 inputs.
The brightness columns (bright_ti4, bright_ti5) are excluded because they come from the same
sensor reading as frp and could leak the target. The preprocessor is fitted on the training
rows only, then applied to validation and test.

## Model
A multi-layer perceptron (FireMLP): 1 to 3 hidden layers with ReLU and dropout, one output
logit, trained with BCEWithLogitsLoss and the Adam optimizer. Early stopping on validation F1;
the best epoch is restored. Optionally the positive class is up-weighted (pos_weight), because
only 25% of rows are positive.

## Tuning (Optuna)
Optuna (TPE sampler, median pruner) maximises validation F1 over: number of layers, hidden
size, dropout, learning rate, weight decay, batch size and class weighting. Weak trials are
pruned early. The test set is never used for tuning.

## Evaluation
The final model is evaluated once on the test set (F1, ROC-AUC, confusion matrix) and compared
with the Project 2 Random Forest. Tracking in MLflow is done by Person 2.

## Limitations
- A satellite detection is not a confirmed fire.
- A random split is optimistic because nearby detections of the same fire are correlated.
- The data covers only 5 days of October 2026, so month is constant.
- A neural network is not guaranteed to beat a Random Forest on small tabular data.