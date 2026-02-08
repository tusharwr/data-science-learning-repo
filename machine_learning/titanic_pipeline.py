import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

URL = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'


def run_titanic_example():
    df = pd.read_csv(URL)
    # minimal preprocessing
    df = df[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']].copy()
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Sex'] = (df['Sex'] == 'male').astype(int)
    X = df.drop(columns=['Survived'])
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    return accuracy_score(y_test, preds)


if __name__ == '__main__':
    acc = run_titanic_example()
    print(f'Titanic pipeline accuracy: {acc:.3f}')
