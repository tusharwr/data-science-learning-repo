from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, precision_score, recall_score


def run_monitoring_pipeline():
    """Simple monitoring pipeline: train, evaluate, and store thresholds."""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    # For multiclass, use weighted average
    prec = precision_score(y_test, preds, average='weighted')
    rec = recall_score(y_test, preds, average='weighted')
    
    return acc, prec, rec


if __name__ == '__main__':
    acc, prec, rec = run_monitoring_pipeline()
    print(f'Monitoring - accuracy: {acc:.3f}, precision: {prec:.3f}, recall: {rec:.3f}')
