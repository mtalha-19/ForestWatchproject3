
import mlflow
from mlflow.tracking import MlflowClient

# Connect to the project's existing MLflow database
mlflow.set_tracking_uri(
    "sqlite:///D%3A/Talha/Forestwatch3/ForestWatchproject3/mlflow.db"
)

client = MlflowClient()

print("Tracking URI:", mlflow.get_tracking_uri())

experiment = client.get_experiment_by_name("ForestWatch-MLP")

if experiment is None:
    print("ERROR: ForestWatch-MLP experiment not found.")
    print("Available experiments:")

    for exp in client.search_experiments():
        print(exp.name, exp.experiment_id)

    raise SystemExit

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    max_results=100
)

for run in runs:
    print("\n" + "=" * 65)
    print("RUN NAME:", run.data.tags.get("mlflow.runName"))
    print("RUN ID:", run.info.run_id)
    print("STATUS:", run.info.status)
    print("PARENT ID:", run.data.tags.get("mlflow.parentRunId"))
    print("ARTIFACT URI:", run.info.artifact_uri)

    artifacts = client.list_artifacts(run.info.run_id)

    if artifacts:
        print("ARTIFACTS:")
        for artifact in artifacts:
            print(" -", artifact.path)
    else:
        print("ARTIFACTS: None")
