# Energy Forecasting

A config-driven experiment setup for comparing models for Germany's electricity
demand forecasting. Run experiments through YAML configs, using a common Optuna
optimizer for HPO and rolling-window splits across models.

The project uses sktime to streamline time-series model fitting, cross-validation
splits, HPO, and evaluation. Each model's runner connects data loading to this
workflow.

Implemented Models:
- ARIMA
- Chronos-2 (pretrained, zero-shot)
- Gradient Boosting (HistGradientBoostingRegressor through sktime YfromX)

Under Development: Build a production-style forecasting demo using Azure Databricks and Azure Data Lake, replaying historical data to simulate incoming observations and trigger preprocessing, inference, and forecast storage.

## Setup

Create and activate the Conda environment:

```powershell
conda env create --file environment.yml
conda activate energy_forecasting
```

Without Conda, use Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scikit-learn matplotlib optuna pyyaml tzdata pmdarima sktime==1.2.0
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

On Linux/macOS, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

## Train, evaluate, and tune

Run from the repository root with the environment active. The examples use
ARIMA. For Ridge, replace the experiment path with
`configs/experiments/ridge_prototype.yaml` and the model path with
`configs/models/ridge_regression.yaml`.

Fit and evaluate with defaults (no HPO):

```powershell
python main.py --stage evaluate --exp-cfg configs/experiments/ARIMA.yaml
```

`evaluate` is the default stage: train/fit the model, run development CV, and
evaluate on the final test set. Add `--mdl-cfg` for optional parameter overrides;
otherwise defaults come from the model function.

HPO only (development CV; no final-test evaluation):

```powershell
python main.py --stage hpo --exp-cfg configs/experiments/ARIMA.yaml --mdl-cfg configs/models/ARIMA.yaml
```

HPO, then fit and evaluate with the selected parameters:

```powershell
python main.py --stage all --exp-cfg configs/experiments/ARIMA.yaml --mdl-cfg configs/models/ARIMA.yaml
```

Reuse saved HPO parameters without tuning again (replace `RUN_ID`):

```powershell
python main.py --stage evaluate --exp-cfg configs/experiments/ARIMA.yaml --hpo-run outputs/hpo_runs/RUN_ID
```

HPO requires a model YAML with search settings. `--hpo-run` loads the best
hyperparameters from a saved HPO run. Use `--run-name` to set the run name.


## Gradient boosting experiment

GBT uses the same CLI, configuration loader, output writer, metrics and plotting
functions as SARIMA and Chronos-2. Experiment settings live in
[`configs/experiments/gradient_boosting.yaml`](configs/experiments/gradient_boosting.yaml);
selected model parameters and HPO settings live in
[`configs/models/gradient_boosting.yaml`](configs/models/gradient_boosting.yaml).

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python main.py --stage evaluate --exp-cfg configs/experiments/gradient_boosting.yaml --mdl-cfg configs/models/gradient_boosting.yaml
```

Use `--stage hpo` to tune on development folds, `--stage all` to tune then evaluate,
or `--hpo-run outputs/hpo_runs/RUN_ID` with `--stage evaluate` to reuse a compatible
search. Omitting the model YAML uses runner defaults, which differ from the reviewed
selected parameters. Archived JSON experiment configurations remain readable.

The reviewed experiment fits 2023-2024 data and evaluates January 2025 residual
load at 15-minute resolution: 96 forecast steps, with origins advancing every
four observations. Weights stay frozen during evaluation. Its 28 features use
lagged load, weather and price plus calendar values. The 676-observation history
includes the existing 60-minute availability buffer; this differs from Chronos-2's
672-observation context. These modelling choices are preserved by the output refactor.

Each run includes `run_manifest.json`. `timing.fit_seconds` records the final
training fit; `timing.cv_validation` and `timing.final_test` record evaluation
and average prediction times. HPO runs record `timing.hpo_seconds`. Prediction
calls are timed separately from feature preparation; final replay time includes
per-origin preparation and scoring, but excludes fitting, initial source loading
and final output generation. `mean_fit_seconds: 0` during replay means no refitting.

The [results index](reports/model_results.md) links the saved forecasts, original
timings, step-96 comparisons and price results. Validate with
`python -m unittest discover -s tests`.

## Outputs

Each run gets a unique folder under `outputs/hpo_runs/` or `outputs/runs/`.
The parent folder is set by `output_root` in the experiment YAML.

Saved files:

- `run_manifest.json`: run settings, status, timings, hardware, and summary.
- `artifacts/split_manifest.json`: development/test boundaries and fold details.
- `artifacts/selected_parameters.json`: model parameters and their source.
- `artifacts/hpo_trials.csv`: trial parameters and validation scores (with HPO).
- `predictions/cv_validation.csv`, `final_test.csv`: actuals, forecasts, and residuals.
- `metrics/cv_validation.json`, `final_test.json`: MAE/RMSE overall and by horizon;
  CV also includes fold scores and their mean.
- `metrics/*_evaluation.csv`: per-fold scores and timings.
- `checkpoints/model.joblib`: fitted development model (Ridge/ARIMA/Gradient Boosting).
- `logs/error.log`: details if output saving fails.

Timing reports mean fit time, mean prediction time, and total evaluation time
separately for validation and test, in seconds. Means are per forecast origin;
total evaluation includes fitting, prediction, scoring, and overhead. For Chronos,
fit means context setup, not weight training. Hardware records the device, CPU
model, and logical core count. These details also appear in the shell summary.

Graphs in `plots/`:

- `forecast_example_1.png` to `forecast_example_3.png`: up to three test forecasts
  against actuals, with recent history and the train/test boundary.
- `final_test_errors_by_horizon.png`: MAE and RMSE by forecast step.
- `final_test_residual_distribution.png`: histogram of actual minus prediction.
- `final_test_residuals_over_time.png`: one-step forecast residuals over time.
- `optuna_validation_history.png`: trial scores and best score so far (with HPO).

HPO-only runs save the manifest, artifacts, and tuning graph. Evaluation runs
save predictions, metrics, and forecast graphs too. Chronos-2 records the
pretrained model ID, resolved revision when available, and inference settings
instead of saving another weights checkpoint.

## Add a model

1. Keep the experiment in `src/models/<model_name>/run.py`. Expose
   `run_experiment(exp_cfg, mdl_cfg=None, run_name=None, stage="evaluate", hpo_run=None)`.
2. Define model defaults inside the runner function. A model YAML supplies
   optional evaluation overrides and is required when starting HPO.
3. Add a dispatch branch in `main.py` and any required dependencies.
4. Use the existing runners as examples for standardized results and call
   `save_run_outputs()`.
5. Save any native checkpoint directly under the returned run's `checkpoints/`
   folder, then call functions from `src/outputs/plot.py` separately.
