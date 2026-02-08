# Model Monitoring

Drift, metrics, simple dashboards (basic → advanced).

## Public datasets

- **Same as ML**: Iris, Wine, Titanic — split by “time” or random splits to simulate drift
- **Synthetic**: Generate two distributions (no drift vs drift) for demos

## Projects

| Level | Notebook | Description |
|-------|----------|-------------|
| Basic | [01_metrics_and_thresholds.ipynb](01_metrics_and_thresholds.ipynb) | Accuracy, precision, recall; set simple thresholds |
| Intermediate | [02_data_drift_psi.ipynb](02_data_drift_psi.ipynb) | PSI on feature distributions (train vs “current”) |
| Advanced | [03_simple_monitoring_pipeline.ipynb](03_simple_monitoring_pipeline.ipynb) | Train model, log predictions, compute drift + metrics |
