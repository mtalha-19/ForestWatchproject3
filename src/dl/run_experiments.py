"""Run Optuna tuning, MLflow tracking, and final MLP evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import pandas as pd

from src.dl.data import load_dl_data
from src.dl.predictor import TorchFirePredictor, save_predictor
from src.dl.trainer import evaluate, train_model
from src.dl.tune import run_study


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "dl"
REPORT_DIR = ROOT / "reports" / "mlflow"
RF_METRICS_PATH = ROOT / "models" / "metrics.json"

EXPERIMENT_NAME = "ForestWatch-MLP"
REGISTERED_MODEL_NAME = "forestwatch-fire-mlp"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune and track the ForestWatch MLP with MLflow."
    )
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def log_trial_callback(study, trial):
    """Log every completed or pruned Optuna trial as a nested MLflow run."""
    history = trial.user_attrs.get("history", [])

    with mlflow.start_run(
        run_name=f"trial-{trial.number}",
        nested=True,
    ):
        mlflow.set_tag("optuna_state", trial.state.name)
        mlflow.log_params(trial.params)

        for row in history:
            epoch = int(row["epoch"])

            mlflow.log_metric("train_loss", row["train_loss"], step=epoch)
            mlflow.log_metric("val_loss", row["val_loss"], step=epoch)
            mlflow.log_metric("val_f1", row["val_f1"], step=epoch)
            mlflow.log_metric("val_auc", row["val_auc"], step=epoch)

        if trial.value is not None:
            mlflow.log_metric("best_val_f1", float(trial.value))

        best_auc = trial.user_attrs.get("best_val_auc")
        if best_auc is not None:
            mlflow.log_metric("best_val_auc", float(best_auc))

        mlflow.log_param("best_epoch", trial.user_attrs.get("best_epoch", -1))


def save_training_plots(history, comparison, confusion_matrix):
    """Create plots for the final model and RF comparison."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [row["train_loss"] for row in history], label="Training loss")
    ax.plot(epochs, [row["val_loss"] for row in history], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("MLP Training and Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [row["val_f1"] for row in history], label="Validation F1")
    ax.plot(epochs, [row["val_auc"] for row in history], label="Validation ROC-AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("MLP Validation Metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "validation_metrics.png", dpi=150)
    plt.close(fig)

    labels = ["Random Forest", "PyTorch MLP"]
    metric_names = ["F1", "ROC-AUC"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metric_names))
    width = 0.35

    ax.bar(
        [v - width / 2 for v in x],
        [comparison["rf"]["f1"], comparison["mlp"]["f1"]],
        width,
        label=labels[0] + " / " + labels[1],
    )

    # Draw the two models separately for a clear comparison.
    ax.clear()
    ax.bar(
        [v - width / 2 for v in x],
        [comparison["rf"]["f1"], comparison["rf"]["roc_auc"]],
        width,
        label="Random Forest",
    )
    ax.bar(
        [v + width / 2 for v in x],
        [comparison["mlp"]["f1"], comparison["mlp"]["roc_auc"]],
        width,
        label="PyTorch MLP",
    )
    ax.set_xticks(list(x), metric_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Random Forest vs PyTorch MLP")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion_matrix)
    ax.set_title("MLP Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks([0, 1], ["Low", "High"])
    ax.set_yticks([0, 1], ["Low", "High"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(confusion_matrix[i][j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def export_runs(experiment_id):
    """Export experiment run information to a CSV report."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        output_format="pandas",
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(REPORT_DIR / "mlflow_runs.csv", index=False)

    print(f"MLflow runs exported: {REPORT_DIR / 'mlflow_runs.csv'}")


def main():
    args = parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    print("\nLoading ForestWatch dataset...")
    data = load_dl_data()

    print(f"Training rows: {len(data.X_train)}")
    print(f"Validation rows: {len(data.X_val)}")
    print(f"Test rows: {len(data.X_test)}")
    print(f"Encoded features: {data.n_features}")
    print(f"FRP threshold: {data.threshold_frp}")

    with open(RF_METRICS_PATH, encoding="utf-8") as file:
        rf_metrics = json.load(file)

    with mlflow.start_run(run_name="optuna-search") as parent_run:
        mlflow.log_params({
            "trials_requested": args.trials,
            "epochs_requested": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
            "training_rows": len(data.X_train),
            "validation_rows": len(data.X_val),
            "test_rows": len(data.X_test),
            "n_features": data.n_features,
        })

        print("\nStarting Optuna hyperparameter search...")

        study = run_study(
            data,
            n_trials=args.trials,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            callbacks=[log_trial_callback],
            study_name=EXPERIMENT_NAME,
        )

        best_params = study.best_params
        best_trial = study.best_trial

        print("\nBest Optuna parameters:")
        print(best_params)
        print("Best validation F1:", best_trial.value)

        mlflow.log_metric("best_optuna_val_f1", float(best_trial.value))

        print("\nTraining final MLP using the best parameters...")

        with mlflow.start_run(run_name="final-model", nested=True):
            mlflow.log_params(best_params)

            result = train_model(
                data,
                params=best_params,
                epochs=args.epochs,
                patience=args.patience,
                seed=args.seed,
            )

            # Evaluate validation and held-out test sets only after tuning.
            val_metrics = evaluate(result.model, data.X_val, data.y_val)
            test_metrics = evaluate(result.model, data.X_test, data.y_test)

            mlflow.log_metrics({
                "best_epoch": result.best_epoch,
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_accuracy": test_metrics["accuracy"],
                "rf_test_f1": rf_metrics["test_f1"],
                "rf_test_roc_auc": rf_metrics["test_roc_auc"],
            })

            # Log the final model's epoch history.
            for row in result.history:
                epoch = int(row["epoch"])
                for key in ["train_loss", "val_loss", "val_f1", "val_auc"]:
                    mlflow.log_metric(key, row[key], step=epoch)

            comparison = {
                "rf": {
                    "f1": rf_metrics["test_f1"],
                    "roc_auc": rf_metrics["test_roc_auc"],
                },
                "mlp": {
                    "f1": test_metrics["f1"],
                    "roc_auc": test_metrics["roc_auc"],
                },
            }

            predictor = TorchFirePredictor(data.preprocessor, result.model)

            save_predictor(
                predictor,
                MODEL_DIR,
                extra={
                    "best_params": best_params,
                    "best_epoch": result.best_epoch,
                    "best_val_f1": result.best_val_f1,
                    "best_val_auc": result.best_val_auc,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "threshold_frp": data.threshold_frp,
                    "rf_test_f1": rf_metrics["test_f1"],
                    "rf_test_roc_auc": rf_metrics["test_roc_auc"],
                },
            )

            save_training_plots(
                result.history,
                comparison,
                test_metrics["confusion_matrix"],
            )

            mlflow.log_dict(
                {
                    "validation": val_metrics,
                    "test": test_metrics,
                    "random_forest": rf_metrics,
                    "comparison": comparison,
                },
                "evaluation_metrics.json",
            )

            mlflow.log_artifacts(str(MODEL_DIR), artifact_path="model_files")
            mlflow.log_artifacts(str(REPORT_DIR), artifact_path="plots")

            # Register the PyTorch network in MLflow.
            mlflow.pytorch.log_model(
                pytorch_model=result.model,
                name="pytorch-mlp",
                registered_model_name=REGISTERED_MODEL_NAME,
                input_example=data.X_train[:5],
            )

            print("\nFinal MLP results:")
            print("Validation F1:", round(val_metrics["f1"], 4))
            print("Validation ROC-AUC:", round(val_metrics["roc_auc"], 4))
            print("Test F1:", round(test_metrics["f1"], 4))
            print("Test ROC-AUC:", round(test_metrics["roc_auc"], 4))
            print("Best epoch:", result.best_epoch)

            print("\nRandom Forest baseline:")
            print("Test F1:", rf_metrics["test_f1"])
            print("Test ROC-AUC:", rf_metrics["test_roc_auc"])

            mlflow.set_tag("registered_model", REGISTERED_MODEL_NAME)
            mlflow.set_tag("final_model", "true")

        print("\nFinal model run completed.")

    export_runs(experiment.experiment_id)

    print("\nExperiment completed successfully!")
    print("Tracking database:", ROOT / "mlflow.db")
    print("Saved model:", MODEL_DIR)
    print("Reports:", REPORT_DIR)
    print("Parent run ID:", parent_run.info.run_id)


if __name__ == "__main__":
    main()