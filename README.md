# ForestWatch

ForestWatch is an interactive dashboard that shows satellite fire detections (NASA FIRMS) and annual tree cover loss (Global Forest Watch) for Australia. It is built for learning and awareness. It is an analytical tool, not an official reporting system.

## 1. Overview

The system loads two public data sources into a PostgreSQL database hosted on Supabase and displays them through a Streamlit dashboard with six tabs:

- Overview
- Fire activity
- Forest loss
- Data quality
- Methodology and limits
- Model

The Model tab uses a saved machine-learning pipeline to estimate whether a satellite fire detection belongs to the high-intensity class.

## 2. Current data

- **Fire detections:** VIIRS SNPP NRT, 13 to 17 October 2026, 11,894 rows.
- **Forest loss:** Annual tree cover loss for Australia, 24 records.

## 3. Setup

1. Clone the repository:

   `git clone https://github.com/Forestwatch-team/Forestwatch.git`

2. Install dependencies (Python 3.12 or newer):

   `python -m pip install -r requirements.txt`

3. Create a file named `.env` in the project root with these five settings:

   - `DB_HOST`
   - `DB_PORT`
   - `DB_NAME`
   - `DB_USER`
   - `DB_PASSWORD`

   Ask the team for the database connection values. Never commit this file.

## 4. How to run

- **Dashboard:** `python -m streamlit run app.py`
- **Automated tests:** `python -m pytest -v`
- **Train the ML model:** `python -m src.ml.train`
- **Data pipeline (team members only):** `python scripts/etl_pipeline.py`

The data pipeline requires the relevant data source keys in `.env`.

**Warning:** `scripts/init_db.py` rebuilds the tables from `sql/schema.sql`. Run it only on an empty test database, never on the shared database.

## 5. Machine-learning model

The saved model is located at:

`models/best_model.joblib`

The model is a scikit-learn Pipeline saved using Joblib. It uses the following eight features:

- latitude
- longitude
- scan
- track
- month
- hour
- daynight
- confidence_class

The target class is based on whether fire radiative power (FRP) reaches or exceeds the 75th percentile calculated from the training data.

### Model performance

| Metric | Result |
| :--- | ---: |
| Baseline CV F1 (Dummy) | 0.2427 |
| Baseline CV F1 (Logistic Regression) | 0.3452 |
| Best CV F1 | 0.7064 |
| Test F1 | 0.7397 |
| Test ROC-AUC | 0.9182 |

The evaluation metrics are stored in `models/metrics.json`.

## 6. Project structure

- `app.py`: Main Streamlit dashboard
- `src/config.py`: Reads database settings from `.env`
- `src/database/`: Database connection and read-only queries
- `src/visualization/`: Chart helpers
- `src/ml/`: ML data preparation, pipeline, training and Model tab interface
- `models/`: Saved model and evaluation metrics
- `scripts/`: ETL pipeline and helper scripts
- `sql/`: Database schema
- `tests/`: Automated tests
- `docs/`: User manual
- `notebooks/`: Exploratory analysis
- `data/`: Project data; raw and processed data files are not stored in Git

## 7. Data sources and attribution

- **Fire detections:** NASA FIRMS (Fire Information for Resource Management System), courtesy of NASA EOSDIS.
- **Tree cover loss:** Global Forest Watch, based on Hansen et al., University of Maryland.

Please credit both providers when sharing results.

## 8. Limitations

- A satellite fire detection is a thermal anomaly. It is not a confirmed fire or burned area. One fire can produce many detections.
- The model predicts the intensity class of a satellite detection, not whether an actual wildfire is confirmed.
- The high-intensity threshold is calculated using the 75th percentile of training-set FRP values.
- A random train/test split can produce optimistic performance estimates compared with testing on future dates or unseen regions.
- The available fire dataset covers a short time window: 13 to 17 October 2026.
- Tree cover loss is not the same as deforestation. It includes harvest, fire and disease.
- The fire table has no country column, so fire filters use date and confidence only.
- The map shows at most 20,000 detections. Times are in UTC.
- The last day of fire data may be partial.
- Confidence class is an output of the satellite detection algorithm, not independent ground verification.

## 9. Testing

The project has 16 automated tests passing, checked on 16 December 2026.

The tests cover:

- Visualization charts
- Database-unavailable handling
- ML data preparation
- Feature engineering and data splitting
- ML pipeline fitting and prediction
- Saved model loading
- Probability prediction
- Model metrics availability

Run all tests using:

`python -m pytest -v`

## 10. Status

| Component | Status |
| :--- | :--- |
| Setup and environment | Completed |
| Database schema and data loading | Completed for available data |
| Dashboard (six tabs) | Completed |
| Saved ML model integration | Completed |
| Model prediction interface | Completed |
| Automated tests (16) | Passed |
| Testing report | Completed |
| 12-month fire data load | Planned |
| Public deployment | Pending |
| Final submission pack | In progress |

## 11. Live demo

Not deployed yet.