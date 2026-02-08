from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


def compute_metrics(y_true, y_pred):
    """Compute basic ML metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return mae, mse, rmse


def run_metrics_example():
    """Simple metrics and thresholds example."""
    rng = np.random.RandomState(42)
    y_true = rng.randn(100)
    y_pred = y_true + rng.randn(100) * 0.1
    mae, mse, rmse = compute_metrics(y_true, y_pred)
    return mae, rmse


if __name__ == '__main__':
    mae, rmse = run_metrics_example()
    print(f'Metrics example - MAE: {mae:.4f}, RMSE: {rmse:.4f}')
