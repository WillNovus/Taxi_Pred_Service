# NYC Taxi Demand Predictor Service

Predicts how many yellow-taxi pickups each of New York City's 265 taxi zones will see in the next hour.

The service is built on the **FTI pattern**: three independent pipelines for **F**eatures, **T**raining and **I**nference. They never call each other. They exchange data only through the [Hopsworks](https://www.hopsworks.ai/) feature store and model registry. GitHub Actions runs them on a schedule, and a Streamlit app shows the predictions on a map of NYC.

| | |
|---|---|
| **Target** | Number of rides starting in a zone in the next hour (`target_rides_next_hour`) |
| **Granularity** | 265 zones × 1 hour |
| **Model input** | The previous 672 hourly ride counts (28 days) for the zone, plus 3 engineered features |
| **Model** | LightGBM regressor in a scikit-learn `Pipeline`, tuned with Optuna |
| **Metric** | Mean absolute error (MAE), in rides per zone per hour |
| **Best offline result** | MAE **2.56**, against **3.68** for the best naive baseline (31% lower) |
| **Deployment gate** | A model is registered only if its test MAE is below **4.0** |
| **Schedule** | Features hourly at :00 · inference hourly at :30 · training on every push to `main` |

---

## Architecture

```mermaid
flowchart LR
    TLC[("NYC TLC trip records<br/>monthly Parquet")]
    FP["Feature pipeline<br/>hourly at :00"]
    FG[("time_series_hourly<br/>feature group")]
    FV[["time_series_hourly<br/>feature view"]]
    TP["Training pipeline<br/>on push to main"]
    MR[("Model registry<br/>taxi_demand_predictor_next_hour")]
    IP["Inference pipeline<br/>hourly at :30"]
    PG[("model_predictions<br/>feature group")]
    APP["Streamlit<br/>prediction map"]
    MON["Streamlit<br/>monitoring"]

    TLC -->|"last 28 days"| FP --> FG --> FV
    FV -->|"last 52 weeks"| TP
    TP -->|"only if test MAE is below 4.0"| MR
    FV -->|"last 672 hours"| IP
    MR -->|"latest version"| IP
    IP --> PG --> APP
    PG --> MON
    FG --> MON
```

Each pipeline is its own script with its own schedule, so one can fail without stopping the others:

- If a feature run is missed, the next run rewrites the missing hours.
- If training fails or a new model misses the quality gate, inference keeps using the last registered model.
- If features are incomplete, inference stops with an error instead of predicting from partial data.

### Shared contract

The pipelines share only these objects, defined in [`src/config.py`](src/config.py):

| Object | Name (version) | Schema | Written by | Read by |
|---|---|---|---|---|
| Feature group | `time_series_hourly_feature_group` (v1), online-enabled | `pickup_hour` (UTC, event time), `pickup_location_id`, `rides`, `pickup_ts` (Unix ms); primary key `pickup_location_id` + `pickup_hour` | Feature pipeline, feature backfill | The feature view below |
| Feature view | `time_series_hourly_feature_view` (v1) | All columns of the group above | — | Training, inference, dashboard |
| Model | `taxi_demand_predictor_next_hour` | 674-column input frame → ride count; schema and input example stored with the model | Training | Inference (latest version), inference backfill (`MODEL_VERSION = 1`) |
| Feature group | `model_predictions_feature_group` (v1) | `pickup_location_id`, `predicted_demand`, `pickup_hour` | Inference, inference backfill | The feature views below |
| Feature view | `model_predictions_feature_view` (v1) | All columns of the group above | — | Dashboard |
| Feature view | `monitoring_feature_view` (v1) | Predictions joined to actual rides on `pickup_hour` + `pickup_location_id` | — | Monitoring dashboard |

---

## Data

**Source.** The data is the [NYC TLC Yellow Taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page): one Parquet file per month, downloaded from the TLC CDN and cached in `data/raw/`. Only two columns are used: `tpep_pickup_datetime` (renamed `pickup_datetime`) and `PULocationID` (renamed `pickup_location_id`).

**Preparation.** All of these steps are in [`src/data.py`](src/data.py), which the notebooks, backfills and pipelines all share:

1. **Validate.** Drop rides whose pickup time falls outside the month the file covers, since the raw files contain some out-of-range timestamps.
2. **Aggregate.** Round each pickup time down to the hour, then count rides per `(pickup_hour, pickup_location_id)`.
3. **Fill gaps.** `add_missing_slots` builds the full grid of every zone ID × every hour and fills the empty cells with 0, so every zone has an unbroken hourly series.
4. **Make supervised examples.** `transform_ts_data_into_features_and_target` slides a 673-hour window along each zone's series. The first 672 values become the features and the last value becomes the target:

   ```
   hour:  t-672  t-671  ...  t-2  t-1 │ t
          └───────── 672 features ────┘ └ target_rides_next_hour
          rides_previous_672_hour ... rides_previous_1_hour
   ```

   The stride (`step_size`) sets how far the window moves between examples.

**Scale.** In notebook 04, the 2022 data held 39,654,634 trips. These became 2,321,400 zone-hours (265 zones × 8,760 hours), which became 89,305 training examples at a stride of 24 hours.

---

## 1. Feature pipeline

[`scripts/feature_pipeline.py`](scripts/feature_pipeline.py) · `make features` · hourly via GitHub Actions

1. Takes a run time `T`: the current UTC hour, or the `--datetime` argument.
2. Fetches every trip in `[T − 28 days, T)`. There is no live trip feed, so `fetch_ride_events_from_data_warehouse` simulates one. It reads the same window **52 weeks earlier** from the TLC files (one or two monthly files) and shifts the timestamps forward by 364 days. Shifting by whole weeks keeps each hour on the same weekday.
3. Turns the trips into the zero-filled hourly grid and adds `pickup_ts` (Unix milliseconds).
4. Inserts the result into `time_series_hourly_feature_group`.

The pipeline writes **28 days** each run, not just the latest hour, so it repairs itself. The feature group is keyed on `(pickup_location_id, pickup_hour)`, so a later run rewrites any hour that an earlier run missed or got wrong.

**Backfill.** Run [`scripts/backfill_feature_group.py`](scripts/backfill_feature_group.py) once before the first training run. It downloads every published month from January 2022 to the current year, transforms it the same way, and inserts the full history in one job.

---

## 2. Training pipeline

[`scripts/training_pipeline.py`](scripts/training_pipeline.py) · `make training` · on push to `main` via GitHub Actions

1. **Load.** Reads training data from `time_series_hourly_feature_view` and keeps the last 52 weeks.
2. **Make examples.** Slides the 672-hour window with a **23-hour stride**. Because the stride is one hour short of a day, each window starts at a different hour of the day, so the training set covers all 24 hours.
3. **Cache.** Saves the examples to `data/cache/features_and_target.parquet`. Pass `--local_path_features_and_target` to train from that file and skip the feature store.
4. **Split by time.** The last 28 days are the test set and everything before is the training set. The data is never shuffled.
5. **Tune.** Runs an Optuna search that minimizes the mean MAE over a 2-fold `TimeSeriesSplit` within the training set. The number of trials is `N_HYPERPARAMETER_SEARCH_TRIALS` (3).

   | Hyperparameter | Search range |
   |---|---|
   | `num_leaves` | 2 – 256 (int) |
   | `feature_fraction` | 0.2 – 1.0 |
   | `bagging_fraction` | 0.2 – 1.0 |
   | `min_child_samples` | 3 – 100 (int) |

6. **Fit** the full pipeline on the training set using the best hyperparameters.
7. **Evaluate** on the 28-day test set, which gives `test_mae`.
8. **Gate.** If `test_mae < MAX_MAE` (4.0), the model is saved with `joblib` and registered in Hopsworks. The registry entry stores `test_mae` as a metric, plus an input/output schema and an input example taken from 10 training rows. Otherwise nothing is registered and the previous model stays in service.
9. **Track.** Each run is a Comet ML experiment that logs the dataset hash and the train/test shapes.

### The model

[`src/model.py`](src/model.py) builds a scikit-learn pipeline. The feature engineering lives inside it, so it is pickled with the model. Inference sends the same 674-column frame used in training, and the model computes its own derived features, so there is no separate feature code to keep in sync at serving time.

```
674 columns ─▶ average_rides_last_4_weeks ─▶ TemporalFeaturesEngineer ─▶ LGBMRegressor
               (FunctionTransformer)          (adds hour, day_of_week;
                                               drops pickup_hour)
```

| Feature | Count | Origin |
|---|---|---|
| `rides_previous_1_hour` … `rides_previous_672_hour` | 672 | Feature-store window |
| `pickup_location_id` | 1 | Passed through as a numeric feature |
| `average_rides_last_4_weeks` | 1 | Mean of the same hour 1, 2, 3 and 4 weeks back (lags 168, 336, 504, 672) |
| `hour`, `day_of_week` | 2 | Derived from `pickup_hour` |
| **Total model inputs** | **676** | |

---

## 3. Inference pipeline

[`scripts/inference_pipeline.py`](scripts/inference_pipeline.py) · `make inference` · hourly at :30 via GitHub Actions

1. **Pick the target hour `T`.** By default, `T` is the current UTC hour minus 365 days.
2. **Load features.** Reads `[T − 28 days, T − 1 h]` from the feature view. It checks that there are exactly 672 rows for every zone and stops with an error if any are missing. It then pivots each zone's series into one 672-lag row ([`src/inference.py`](src/inference.py)).
3. **Load the model.** Takes the latest version of `taxi_demand_predictor_next_hour` from the registry.
4. **Predict.** Rounds each prediction to a whole number of rides.
5. **Write** `(pickup_location_id, predicted_demand, pickup_hour)` to `model_predictions_feature_group`.

The dashboard and the monitoring view read predictions from the feature store, never from the model, so they don't depend on when inference runs.

**Backfill.** [`scripts/backfill_inference.py`](scripts/backfill_inference.py) runs the same steps for every hour from `--from_datetime` to `--to_datetime`. It uses the model version pinned in `MODEL_VERSION`.

---

## Model development

The notebooks in [`notebooks/`](notebooks/) record how the model was chosen. Every experiment uses the same data and split:

- **Data:** all of 2022, turned into 672-hour windows at a 24-hour stride (notebook 04).
- **Split:** the cutoff is 2022-06-01. The training set is January–May (32,595 examples) and the test set is June–December (56,710 examples).

| Notebook | Approach | Test MAE |
|---|---|---|
| 06 | Baseline: same as the previous hour | 6.06 |
| 06 | Baseline: same hour one week ago | 3.68 |
| 06 | Baseline: mean of the same hour over the last 4 weeks ¹ | 5.93 |
| 07 | XGBoost, default parameters | 2.71 |
| 08 | LightGBM, default parameters | 2.58 |
| 09 | LightGBM + engineered features (4-week average, hour, weekday) | 2.59 |
| 10 | LightGBM + engineered features + Optuna (5 trials) | **2.56** |

The tuned LightGBM pipeline cuts MAE by 31% compared with the best baseline. The engineered features did not help on their own with default parameters (2.58 → 2.59), but they are part of the tuned model that scored best.

Notebook 13 tested the training pipeline end to end on data read from the feature store, with 3 Optuna trials. It used a cutoff of 2022-12-15, with 88,775 training and 110,770 test examples, and reached a test MAE of 2.71. The production pipeline tests on the last 28 days only, so its numbers aren't directly comparable with this table.

¹ The notebook's 4-week baseline has a typo: it uses lag 31 h where it should use lag 168 h. Its MAE therefore understates that baseline. The `average_rides_last_4_weeks` feature in [`src/model.py`](src/model.py) uses the correct lags.

| # | Notebook | Purpose |
|---|---|---|
| 01 | `load_and_validate_raw_data` | Download monthly Parquet files and drop out-of-range pickups |
| 02 | `transform_raw_data_into_ts_data` | Aggregate to hourly counts per zone and zero-fill gaps |
| 03 | `transform_ts_data_into_features_and_targets` | Prototype the sliding window, using one week of history |
| 04 | `transform_raw_data_into_features_and_targets` | Build the 2022 dataset: 672 lags, 24-hour stride |
| 05 | `visualize_training_data` | Plot example windows and their targets |
| 06 | `baseline_model` | Three heuristic baselines |
| 07 | `xgboost_model` | XGBoost regressor |
| 08 | `lightgbm_model` | LightGBM regressor |
| 09 | `lightgbm_model_with_feature_engineering` | Add the 4-week average and calendar features |
| 10 | `lightgbm_model_with_hyperparameter_tuning` | Optuna search with time-series cross-validation |
| 11 | `backfill_feature_store` | Load 2022 onward into the feature group |
| 12 | `feature_pipeline` | Prototype of the hourly feature pipeline |
| 13 | `model_training_pipeline` | Train from the feature view and push to the registry |
| 14 | `inference_pipeline` | Batch predictions written back to the feature store |

---

## Orchestration

GitHub Actions workflows in [`.github/workflows/`](.github/workflows/). Each one can also be started by hand (`workflow_dispatch`). Each workflow installs uv, runs `uv sync --locked` to set up Python 3.11 and the locked dependencies, then runs a `make` target.

| Workflow | Trigger | Runs |
|---|---|---|
| `feature-pipeline` | Cron `0 * * * *` (every hour, on the hour) | `make features` |
| `inference-pipeline` | Cron `30 * * * *` (every hour, at half past) | `make inference` |
| `training-pipeline` | Push to `main` | `make training` |

Inference runs 30 minutes after the feature pipeline, which leaves time for the feature insert job to finish.

The workflows need these repository secrets:

- `HOPSWORKS_API_KEY`
- `HOPSWORKS_PROJECT_NAME`
- `COMET_ML_API_KEY`
- `COMET_ML_WORKSPACE`
- `COMET_ML_PROJECT_NAME` (inference workflow)
- `COMET_ML_PROJECT_WORKSPACE` (the training workflow reads the Comet project name from this secret)

---

## Dashboards

**Prediction map** ([`src/frontend.py`](src/frontend.py), `make frontend`). Like the inference pipeline, it targets the current UTC hour minus 365 days. It:

- downloads the TLC taxi-zone shapefile;
- joins it to the predictions from the feature store;
- draws a pydeck GeoJSON map of NYC with each zone shaded from black (low demand) to green (high demand), and a tooltip showing the zone name and predicted rides;
- plots the 672-hour history and the prediction for the 10 zones with the highest predicted demand.

Results from the feature store are cached with `st.cache_data`.

**Monitoring** ([`src/frontend_monitoring.py`](src/frontend_monitoring.py), `make monitoring`). Joins the predictions to the actual ride counts through `monitoring_feature_view`, over the 30 days up to the hour that inference targets (the current UTC hour minus 365 days). It charts:

- MAE per hour across all zones;
- MAE per hour for each of the 10 busiest zones.

If the window has no predictions, the dashboard shows a warning instead of charts. Fill the window with `scripts/backfill_inference.py`.

The feature view's query has no date filter. Hopsworks saves a view's query when the view is created, so a filter would lock in the first run's dates. The date range is applied when the data is read instead.

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Data | pandas 2, NumPy 2, PyArrow/Parquet |
| Model | LightGBM in a scikit-learn `Pipeline` (XGBoost used for comparison) |
| Hyperparameter tuning | Optuna |
| Feature store and model registry | Hopsworks 4 (`hopsworks`, which includes `hsfs` and `hsml`) |
| Experiment tracking | Comet ML |
| Scheduling | GitHub Actions (cron) |
| Dashboards | Streamlit, pydeck, Plotly, GeoPandas |
| CLI | `argparse`, Python Fire |
| Dependency management | [uv](https://docs.astral.sh/uv/) (`uv.lock`) |
| Tests | pytest |

---

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.11 from `.python-version` if you don't have it
- A Hopsworks account and API key
- A Comet ML account and API key (training only)

### Install

```bash
git clone https://github.com/WillNovus/Taxi_Pred_Service.git
cd Taxi_Pred_Service
make sync          # runs uv sync: creates .venv from uv.lock
```

### Configure

Create a `.env` file in the project root:

```env
HOPSWORKS_API_KEY=your_hopsworks_key      # required: src/config.py fails to import without it
COMET_ML_API_KEY=your_comet_key           # training only
COMET_ML_WORKSPACE=your_workspace         # training only
COMET_ML_PROJECT_NAME=your_project        # training only
DISCORD_WEBHOOK_URL=...                   # optional; used by src/discord.py (not yet called by any pipeline)
```

Then set `HOPSWORKS_PROJECT_NAME` in [`src/config.py`](src/config.py) to your Hopsworks project.

### First run

```bash
uv run python scripts/backfill_feature_group.py   # 1. load history into the feature store (large download)
make training                                      # 2. train, evaluate and register a model
make inference                                     # 3. write one hour of predictions
make frontend                                      # 4. open the prediction map
```

After the first run, the scheduled workflows keep features and predictions up to date.

### Commands

| Command | What it does |
|---|---|
| `make sync` | Install or update dependencies from `uv.lock` |
| `make features` | Run the feature pipeline for the current UTC hour |
| `make training` | Run the training pipeline |
| `make inference` | Run the inference pipeline |
| `make frontend` | Start the prediction map |
| `make monitoring` | Start the monitoring dashboard |
| `make test` | Run the import and deprecation checks (no API keys needed) |

Some pipelines take arguments:

```bash
# Features for a specific hour
uv run python scripts/feature_pipeline.py --datetime "2025-01-15 14:00:00"

# Train from the cached dataset instead of the feature store
uv run python scripts/training_pipeline.py --local_path_features_and_target data/cache/features_and_target.parquet

# Write predictions for every hour in a range
uv run python scripts/backfill_inference.py --from_datetime "2025-01-01 00:00" --to_datetime "2025-01-02 00:00"
```

### Tests

`make test` runs [`tests/test_imports.py`](tests/test_imports.py), 45 checks in all. They import the standard library, third-party and internal modules (using a dummy Hopsworks key), and warn about deprecated package versions.

---

## Project structure

```
Taxi_Pred_Service/
├── .github/workflows/
│   ├── feature_pipeline.yml       # hourly at :00
│   ├── inference_pipeline.yml     # hourly at :30
│   └── training_pipeline.yml      # on push to main
├── scripts/
│   ├── feature_pipeline.py        # F: raw trips → hourly features → feature store
│   ├── training_pipeline.py       # T: features → tuned LightGBM → model registry
│   ├── inference_pipeline.py      # I: features + model → predictions → feature store
│   ├── backfill_feature_group.py  # one-off load of 2022 onward into the feature group
│   └── backfill_inference.py      # predictions for a past range of hours
├── src/
│   ├── config.py                  # feature group, feature view and model names; constants
│   ├── data.py                    # download, validation, hourly aggregation, windowing
│   ├── data_split.py              # time-based train/test split
│   ├── model.py                   # feature-engineering transforms + LightGBM pipeline
│   ├── inference.py               # feature batch loading, prediction, prediction loading
│   ├── feature_store_api.py       # Hopsworks feature group and feature view helpers
│   ├── model_registry_api.py      # Hopsworks model registry push and pull
│   ├── monitoring.py              # predictions ⋈ actuals query
│   ├── frontend.py                # Streamlit prediction map
│   ├── frontend_monitoring.py     # Streamlit monitoring dashboard
│   ├── plot.py                    # time-series plots
│   ├── discord.py                 # optional Discord webhook notifier
│   ├── logger.py                  # logger setup
│   └── paths.py                   # data/ and model/ paths (created on import)
├── notebooks/                     # 01–14: exploration, modelling and pipeline prototypes
├── tests/test_imports.py          # import health and deprecation checks
├── data/                          # git-ignored: raw/, transformed/, cache/
├── model/                         # git-ignored: local model.pkl
├── Makefile
├── pyproject.toml
├── uv.lock
└── .python-version                # 3.11
```

---

## Design decisions

- **The FTI split.** Features, training and inference are separate programs on separate schedules, and they share nothing but feature-store objects and registered models. Each can be changed, rerun or debugged without touching the others.
- **Replaying history as a live feed.** Shifting real data forward by 52 weeks gives the feature pipeline realistic hourly data without a live feed. Because the shift is a whole number of weeks, daily and weekly patterns stay in place.
- **Self-repairing features.** Each feature run rewrites the last 28 days, so a missed run is fixed by the next one.
- **One copy of the transforms.** The notebooks, backfills and pipelines all use the same functions in `src/data.py`. The model's feature engineering lives inside the scikit-learn pipeline, so training and serving can't compute features differently.
- **Validation that respects time.** Both the test split and the cross-validation inside the Optuna search are ordered by time, so the model is never scored on hours earlier than the data it trained on.
- **A quality gate before deployment.** A model is registered only if its test MAE is below 4.0. Otherwise the previous model keeps serving.
- **Predictions stored as features.** Predictions go into a feature group, so the dashboard reads them without loading a model, and monitoring can join them to actual rides with a feature-store query.
- **Refusing partial inputs.** Inference stops if any zone is missing any of its 672 hours, rather than predicting from incomplete history.

---

## Known issues

- **Comet ML doesn't record the test MAE.** Each run logs the dataset hash and data shapes only. The test MAE is stored only as a metric on the registered model.
