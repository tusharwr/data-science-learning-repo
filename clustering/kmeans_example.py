from sklearn.cluster import KMeans
from sklearn.datasets import load_iris

def run_kmeans_iris():
    """Simple K-Means clustering on Iris dataset."""
    X, y = load_iris(return_X_y=True)
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)
    return float(kmeans.inertia_)


if __name__ == '__main__':
    inertia = run_kmeans_iris()
    print(f'K-Means inertia (Iris): {inertia:.2f}')
