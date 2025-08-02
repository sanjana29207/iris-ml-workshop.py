python

import pandas as per pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X = pd.dataframe(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=68)

model = logisticregression(max_iter=300)
model.fit(X_train, y_train)

y_pred = model.predict(y_test)

print("Accuracy:", accuracy_score(x_test, x_pred))
print("\nClassification report:\n", classification_report(x_test, x_pred, target_names=iris.target_names))
print(thank you)

