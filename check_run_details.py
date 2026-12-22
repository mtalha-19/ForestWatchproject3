
import mlflow

for exp in mlflow.search_experiments():

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id]
    )

    if runs.empty:
        continue

    print("\n" + "=" * 60)
    print("EXPERIMENT:", exp.name)
    print("TOTAL RUNS:", len(runs))

    for _, run in runs.head(3).iterrows():

        print("\nRun ID:", run["run_id"])
        print("Status:", run["status"])
        print("Start time:", run["start_time"])

        params = {
            k.replace("params.", ""): v
            for k, v in run.items()
            if k.startswith("params.") and v is not None
        }

        metrics = {
            k.replace("metrics.", ""): v
            for k, v in run.items()
            if k.startswith("metrics.") and v is not None
        }

        print("Parameters:", params)
        print("Metrics:", metrics)
