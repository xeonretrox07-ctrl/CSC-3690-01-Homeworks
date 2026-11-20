# Kayleb "Xeon" Gonzalez
# CSC 3690 01 Chapter 4 Homework 4.2

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv('cleaned_merged_heart_dataset.csv')

print("5 rows of dataset:")
print(df.head())
print("Dataset info:")
print(df.info())

target_col = 'target' if 'target' in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(" Sample predictions vs actual:")
results = pd.DataFrame({'Actual': y_test.values[:10], 'Predicted': y_pred[:10]})
print(results)

accuracy = accuracy_score(y_test, y_pred)
print(f'\nModel accuracy: {accuracy * 100:.2f}%')