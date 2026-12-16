"""Train, tune and evaluate the fire-intensity classifier."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

from src.ml.data import load_fire_data, prepare_data, split_data
from src.ml.pipeline import build_pipeline

MODELS_DIR = Path("models")
SEED = 42


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = prepare_data(load_fire_data(use_cache=True))
    X_train, X_test, y_train, y_test, thr = split_data(df)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baselines = {
        "dummy": DummyClassifier(strategy="stratified", random_state=SEED),
        "logreg": LogisticRegression(max_iter=1000),
    }
    baseline_f1 = {}
    for name, model in baselines.items():
        scores = cross_val_score(build_pipeline(model), X_train, y_train, cv=cv, scoring="f1")
        baseline_f1[name] = round(float(scores.mean()), 4)

    search = RandomizedSearchCV(
        build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
        param_distributions={
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_leaf": [1, 3, 5],
            "model__class_weight": [None, "balanced"],
        },
        n_iter=15, cv=cv, scoring="f1", random_state=SEED, n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    pd.DataFrame(search.cv_results_).to_csv(MODELS_DIR / "cv_results.csv", index=False)

    best = search.best_estimator_
    y_pred = best.predict(X_test)  # the test set is used once
    y_proba = best.predict_proba(X_test)[:, 1]
    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=SEED, scoring="f1")

    metrics = {
        "threshold_frp": round(thr, 3),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "baseline_cv_f1": baseline_f1,
        "best_params": search.best_params_,
        "best_cv_f1": round(float(search.best_score_), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "permutation_importance": {
            c: round(float(v), 4) for c, v in zip(X_test.columns, imp.importances_mean)
        },
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(best, MODELS_DIR / "best_model.joblib", compress=3)
    print(classification_report(y_test, y_pred))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()