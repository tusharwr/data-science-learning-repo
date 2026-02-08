from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import load_iris


def run_encoding_scaling():
    """Simple encoding and scaling example."""
    X, y = load_iris(return_X_y=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    return float(X_scaled.mean()), float(X_scaled.std())


if __name__ == '__main__':
    mean_val, std_val = run_encoding_scaling()
    print(f'Scaled data - mean: {mean_val:.4f}, std: {std_val:.4f}')
