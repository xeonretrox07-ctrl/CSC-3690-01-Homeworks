# Kayleb "Xeon" Gonzalez
# CSC 3690 Chapter 4 Homework 4.4

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Part 1: Reading and displaying the data
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df = pd.read_csv('Credit Card Customer Data.csv')

print(df.head(10))

print(df.shape)

df.info()

print(df.describe())

# Part 2: Preparing the features
X = df.drop(columns=["Sl_No", "Customer Key"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(X.shape)
print(X_scaled[0].round(2))

# Part 3: Elbow Method
inertias = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X_scaled)
    inertias.append(model.inertia_)
    print(k, round(model.inertia_, 2))

plt.plot(range(1, 11), inertias, "bo-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# Part 4: Building the K-Means model
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
kmeans.fit(X_scaled)
df["Cluster"] = kmeans.labels_
print(df["Cluster"].value_counts().sort_index())
print(df.head())

# Part 5: Displaying the cluster centers
print(kmeans.cluster_centers_)

centers= pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=X.columns
)

print("Cluster centers (original units):")
print(centers.round(2))