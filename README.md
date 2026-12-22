# ForestWatch

ForestWatch is an interactive dashboard that shows satellite fire detections (NASA FIRMS) and annual tree cover loss (Global Forest Watch) for Australia. It also includes two machine-learning models that estimate whether a fire detection belongs to the high-intensity class. It is built for learning and awareness. It is an analytical tool, not an official reporting system.

**Live demo:** [add the Streamlit URL here after deployment]

## 1. Overview

The system loads two public data sources into a PostgreSQL database hosted on Neon and displays them through a Streamlit dashboard with six tabs:

- Overview
- Fire activity
- Forest loss
- Data quality
- Methodology and limits
- Model

The Model tab compares a Random Forest and a neural network (MLP) trained on the same fire detections, and lets you test a single detection.

## 2. Current data

- **Fire detections:** VIIRS SNPP NRT, 13 to 17 October 2026, 11,894 rows.
- **Forest loss:** Annual tree cover loss for Australia, 24 records.

## 3. Project structure

- `app.py`: Main Streamlit dashboard
- `src/config.py`: Reads database settings from environment variables
- `src/database/`: Database connection and read-only queries
- `src/visualization/`: Chart helpers
- `src/ml/`: ML data preparation, Random Forest pipeline, training and Model tab
- `src/dl/`: PyTorch MLP: data, model, training, Optuna tuning, prediction
- `models/`: Saved models and evaluation metrics
- `scripts/`: ETL pipeline and database helper scripts
- `sql/`: Database schema
- `tests/`: Automated tests
- `docs/`: Problem definitions and user manual
- `notebooks/`: Exploratory analysis and experiments
- `reports/`: ETL summary and MLflow report figures

Raw and processed data files are not stored in Git.

## 4. Setup

1. Clone the repository:

   ```
   git clone https://github.com/mtalha-19/ForestWatchproject3.git
   cd ForestWatchproject3
   ```

2. Create and activate a virtual environment (Python 3.12 or newer):

   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1      # Windows PowerShell
   source .venv/bin/activate         # macOS / Linux
   ```

3. Install the dependencies:

   ```
   python -m pip install -r requirements.txt -r requirements-dev.txt
   ```

   The deep-learning and MLflow parts also need `torch`, `mlflow` and `optuna`. These are not in `requirements.txt`, because the deployed dashboard does not need them.

4. Create a file named `.env` in the project root. It is ignored by Git and must never be committed:

   ```
   DB_HOST=your-neon-host.neon.tech
   DB_PORT=5432
   DB_NAME=neondb
   DB_USER=your-user
   DB_PASSWORD=your-password
   PGSSLMODE=require
   ```

   Get the values from the Neon dashboard (**Connect**, pooled connection). Ask the team for the values if you are joining an existing database.

## 5. How to run

- **Check the database connection:** `python -m scripts.check_db`
- **Dashboard:** `python -m streamlit run app.py`
- **Automated tests:** `python -m pytest -v`
- **Train the Random Forest:** `python -m src.ml.train`
- **Train the MLP with Optuna:** `python -m src.dl.run_experiments`
- **View MLflow runs:** `mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db`, then open http://127.0.0.1:5000. The experiment is `forestwatch-fire-intensity` and the registered model is `forestwatch-fire-mlp`.
- **Data pipeline (team members only):** `python scripts/etl_pipeline.py`. This needs the FIRMS and Global Forest Watch files in `scripts/`, which are not stored in Git.

**Warning:** `scripts/init_db.py` drops and recreates the tables from `sql/schema.sql`. Run it only on an empty test database, never on the shared database. Running the ETL again on a loaded database can duplicate fire rows.

## 6. Database setup for a new database

1. Create a free PostgreSQL database on Neon and copy its connection details into `.env` (section 4).
2. Create the tables on the empty database: `python -m scripts.init_db`
3. Load the data: `python scripts/etl_pipeline.py`
4. Check the row counts: `python scripts/verify_db.py`. Expect 24 forest loss rows and 11,894 fire rows for the current data.

## 7. Machine-learning models

Both models predict whether a fire detection belongs to the high-intensity class. The target is whether its fire radiative power (FRP) reaches or exceeds the 75th percentile of FRP in the training data (10.295).

The data is split randomly into 9,515 training rows and 2,379 test rows.

### Random Forest (scikit-learn)

The saved model is a scikit-learn pipeline at `models/best_model.joblib`. It uses eight features: latitude, longitude, scan, track, month, hour, daynight and confidence class. Hyperparameters were chosen with cross-validation on the training set.

### MLP (PyTorch)

The saved model is in `models/dl/`. It has two hidden layers of 64 units, 11 input features after preprocessing, and is tuned with Optuna on a validation split. Predictions in the app use NumPy, so the deployed dashboard does not need PyTorch. The training runs are logged to MLflow.

### Model performance

| Metric | Random Forest | MLP |
| :--- | ---: | ---: |
| Baseline CV F1 (Dummy) | 0.2427 | — |
| Baseline CV F1 (Logistic Regression) | 0.3452 | — |
| Best CV F1 (training set) | 0.7064 | — |
| Validation F1 | — | 0.5649 |
| Test F1 | 0.7397 | 0.5816 |
| Test ROC-AUC | 0.9182 | 0.8192 |
| Test precision | — | 0.4398 |
| Test recall | — | 0.8583 |

The Random Forest is the stronger model on this data. The evaluation metrics are stored in `models/metrics.json` and `models/dl/config.json`.

## 8. Testing

The project has 22 automated tests. All 22 pass.

The tests cover:

- Visualization charts
- Database-unavailable handling
- ML data preparation, feature engineering and data splitting
- ML pipeline fitting and prediction
- Saved model loading and probability prediction
- Model metrics availability
- MLP data, training, saving, loading and NumPy prediction

Run all tests with `python -m pytest -v`. The deep-learning tests need `torch`.

## 9. Deployment

The dashboard is deployed on Streamlit Community Cloud.

1. Go to share.streamlit.io and create a new app with:
   - Repository: `mtalha-19/ForestWatchproject3`
   - Branch: `main`
   - Main file path: `app.py`
   - Python version: 3.12
2. In **Advanced settings → Secrets**, add the same values as the `.env` file:

   ```toml
   DB_HOST = "your-neon-host.neon.tech"
   DB_PORT = "5432"
   DB_NAME = "neondb"
   DB_USER = "your-user"
   DB_PASSWORD = "your-password"
   PGSSLMODE = "require"
   ```

3. Deploy the app. Streamlit Community Cloud reads the secrets and passes them to the app as environment variables.

The Neon free tier pauses idle databases, so the first load after a quiet period can be slow.

## 10. Limitations

- A satellite fire detection is a thermal anomaly. It is not a confirmed fire or burned area. One fire can produce many detections.
- The model predicts the intensity class of a satellite detection, not whether an actual wildfire is confirmed.
- The high-intensity threshold is calculated from the training data's 75th percentile of FRP.
- The split is random. Fire detections are clustered in space and time, so a random split can give more optimistic results than testing on future dates or unseen regions.
- The fire data covers only 13 to 17 October 2026. Because of this, `month` has the same value for every row, and its permutation importance is 0. It carries no information in this model.
- The Random Forest and MLP were tuned differently. The Random Forest used cross-validation on the training set, and the MLP used a separate validation split with early stopping.
- Tree cover loss is not the same as deforestation. It includes harvest, fire and disease.
- The fire table has no country column, so fire filters use date and confidence only.
- The map shows at most 20,000 detections. Times are in UTC.
- The last day of fire data may be partial.
- Confidence class is an output of the satellite detection algorithm, not independent ground verification.

## 11. Data sources and attribution

- **Fire detections:** NASA FIRMS (Fire Information for Resource Management System), courtesy of NASA EOSDIS.
- **Tree cover loss:** Global Forest Watch, based on Hansen et al., University of Maryland.

Please credit both providers when sharing results.

## 12. Status

| Component | Status |
| :--- | :--- |
| Setup and environment | Completed |
| Database on Neon: schema and data loading | Completed for available data |
| Dashboard (six tabs) | Completed |
| Random Forest model and prediction | Completed |
| MLP model, MLflow tracking and prediction | Completed |
| Automated tests (22) | Passed |
| Public deployment | [update after deployment] |
| 12-month fire data load | Planned |
| Final submission pack | In progress |
