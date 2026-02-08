import numpy as np


def psi(expected, actual, buckets=10):
    """Population Stability Index (simple implementation)."""
    breakpoints = np.linspace(0, 1, buckets + 1)
    expected_percents = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    # avoid div-by-zero
    actual_percents = np.where(actual_percents == 0, 1e-6, actual_percents)
    expected_percents = np.where(expected_percents == 0, 1e-6, expected_percents)
    return np.sum((expected_percents - actual_percents) * np.log(expected_percents / actual_percents))


def run_drift_example():
    # synthetic example: baseline from normal, current shifted
    rng = np.random.RandomState(42)
    base = rng.normal(loc=0.0, scale=1.0, size=1000)
    current = rng.normal(loc=0.3, scale=1.2, size=1000)
    return float(psi(base, current))


if __name__ == '__main__':
    v = run_drift_example()
    print(f'PSI (synthetic): {v:.4f}')
