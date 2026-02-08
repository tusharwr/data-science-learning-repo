from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def run_text_bow():
    data = fetch_20newsgroups(subset='train', categories=['rec.sport.baseball','sci.med'])
    X = data.data
    y = data.target
    vect = CountVectorizer(stop_words='english', max_features=2000)
    Xv = vect.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xv, y, test_size=0.25, random_state=42)
    clf = MultinomialNB()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    return accuracy_score(y_test, preds)


if __name__ == '__main__':
    acc = run_text_bow()
    print(f'BOW text classification accuracy: {acc:.3f}')
