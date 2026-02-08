from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def run_ner_basics():
    """Simple NER-like demo using text classification with a small dataset subset."""
    data = fetch_20newsgroups(subset='train', categories=['sci.med', 'sci.space'])
    X = data.data
    y = data.target
    vect = TfidfVectorizer(max_features=500, stop_words='english')
    Xv = vect.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xv, y, test_size=0.25, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    return accuracy_score(y_test, preds)


if __name__ == '__main__':
    acc = run_ner_basics()
    print(f'NER-like classifier accuracy: {acc:.3f}')
