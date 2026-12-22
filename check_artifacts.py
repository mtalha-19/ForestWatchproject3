
import mlflow

experiments = mlflow.search_experiments()

for exp in experiments:
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id]
    )

    if runs.empty:
        continue

    print(f"\n{'=' * 50}")
    print(f"EXPERIMENT: {exp.name}")
    print(f"TOTAL RUNS: {len(runs)}")

    for run_id in runs["run_id"].head(3):
        print(f"\nRUN ID: {run_id}")

        try:
            artifacts = mlflow.artifacts.list_artifacts(run_id)

            if not artifacts:
                print("No artifacts found.")

            for artifact in artifacts:
                print(
                    artifact.path,
                    "| Directory:",
                    artifact.is_dir
                )

        except Exception as error:
            print("Artifact inspection error:", error)
