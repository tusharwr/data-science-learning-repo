from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler


def run_feature_selection():
    """Simple feature selection example using SelectKBest."""
    X, y = load_iris(return_X_y=True)
    selector = SelectKBest(score_func=f_classif, k=2)
    X_selected = selector.fit_transform(X, y)
    scores = selector.scores_
    return float(scores.max()), float(scores.min())


if __name__ == '__main__':
    max_score, min_score = run_feature_selection()
    print(f'Feature selection - max score: {max_score:.2f}, min score: {min_score:.2f}')
