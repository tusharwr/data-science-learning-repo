from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def run_sentiment():
    """Simple sentiment analysis using 20newsgroups as proxy."""
    data = fetch_20newsgroups(subset='train', categories=['alt.atheism', 'talk.religion.misc'])
    X = data.data
    y = data.target
    vect = TfidfVectorizer(max_features=1000, stop_words='english')
    Xv = vect.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xv, y, test_size=0.25, random_state=42)
    clf = LinearSVC(max_iter=2000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    return accuracy_score(y_test, preds)


if __name__ == '__main__':
    acc = run_sentiment()
    print(f'Sentiment classification accuracy: {acc:.3f}')
