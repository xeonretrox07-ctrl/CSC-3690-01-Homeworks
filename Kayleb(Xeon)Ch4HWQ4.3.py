# Kayleb "Xeon" Gonzalez
# Chapter 4 Homework Question 4.3

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('CAR DETAILS FROM CAR DEKHO.csv')

print("First 5 rows of Car Dataset:")
print(df.head())
print("\n Dataset summary:")
print(df.info())

df_clean = df.drop('name', axis=1)
df_clean = pd.get_dummies(df_clean, drop_first=True)

X = df_clean.drop('selling_price', axis=1)
y = df_clean['selling_price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation and Error Metrics:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R-squared (R2) Score:", r2)
