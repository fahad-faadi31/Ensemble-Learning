import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

df = pd.read_csv("heart.csv")
print(df.isnull().sum())

X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
tree = DecisionTreeClassifier(random_state=42)
bag_model = BaggingClassifier(
    estimator=tree,
    n_estimators=10,
    random_state=42
)
bag_model.fit(X_train, y_train)
y_pred = bag_model.predict(X_test)
print(y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
scores = cross_val_score(bag_model,X,y,cv=5)
print("Cross Validation Scores:")
print(scores)

print("Average Accuracy:")
print(scores.mean())