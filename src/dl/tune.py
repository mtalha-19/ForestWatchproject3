"""Optuna hyperparameter search for the PyTorch model (validation set only)."""
import optuna

from src.dl.data import DLData
from src.dl.trainer import train_model


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 3),
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "use_pos_weight": trial.suggest_categorical("use_pos_weight", [False, True]),
    }


def make_objective(data: DLData, epochs: int = 40, patience: int = 8, seed: int = 42):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        history = []

        def on_epoch(epoch, metrics):
            history.append(metrics)
            trial.report(metrics["val_f1"], step=epoch)
            if trial.should_prune():
                trial.set_user_attr("history", history)  # keep curves of pruned trials too
                raise optuna.TrialPruned()

        result = train_model(data, params, epochs=epochs, patience=patience,
                             seed=seed, on_epoch=on_epoch)
        trial.set_user_attr("history", result.history)
        trial.set_user_attr("best_epoch", result.best_epoch)
        trial.set_user_attr("best_val_auc", result.best_val_auc)
        return result.best_val_f1

    return objective


def run_study(data: DLData, n_trials: int = 30, epochs: int = 40, patience: int = 8,
              seed: int = 42, callbacks=None, study_name: str = "forestwatch-mlp") -> optuna.Study:
    """Maximise validation F1. callbacks follow Optuna's signature: cb(study, trial)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    study.optimize(make_objective(data, epochs, patience, seed), n_trials=n_trials,
                   callbacks=callbacks)
    return study