
import mlflow
import pandas as pd

experiment = mlflow.get_experiment_by_name("ForestWatch-MLP")

if experiment is None:
    print("ForestWatch-MLP experiment not found.")
else:
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    columns = [
        "run_id",
        "status",
        "start_time",
        "metrics.test_f1",
        "metrics.test_roc_auc",
        "metrics.test_accuracy",
        "metrics.val_f1",
        "metrics.val_auc",
        "params.hidden_size",
        "params.lr",
        "params.best_epoch"
    ]

    available = [c for c in columns if c in runs.columns]

    print("\nALL MLP RUNS")
    print(runs[available].to_string(index=False))

    print("\nTotal runs:", len(runs))
    print("Finished runs:", (runs["status"] == "FINISHED").sum())
