# %% [markdown]
# # Unsupervised Learning: K-Means Clustering (Iris)

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot
from pandas.plotting import scatter_matrix
from sklearn.cluster import KMeans

# %% Load the data
df = pd.read_csv(Path(__file__).parent / "data" / "Iris.csv")

# %% Check for invalid zeros and missing values
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
df[features] = df[features].replace(0, np.nan)
print(df.isnull().sum())

# %% Explore the data
print(df.shape)
print(df.dtypes)
print(df.head(5))
print(df.describe())
print(df.groupby("Species").size())

# %% Histograms
df.hist(figsize=(12, 8))
pyplot.show()

# %% Density plots
df.plot(kind="density", subplots=True, layout=(3, 3), sharex=False,
        legend=True, fontsize=10, figsize=(12, 16))
pyplot.show()

# %% Box plots
df.plot(kind="box", subplots=True, layout=(3, 3), sharex=False, figsize=(12, 8))
pyplot.show()

# %% Scatter matrix
scatter_matrix(df, alpha=0.8, figsize=(15, 15))
pyplot.show()

# %% Fit K-Means with 3 clusters (the species labels are not used)
X = df[features].values
model = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300,
               random_state=7)
model.fit(X)
centroids = model.cluster_centers_
print(centroids)

# %% Cluster labels
print(model.labels_[::10])  # every 10th record
print(model.labels_)        # all records

# %% Plot clusters and centroids (sepal length vs. sepal width)
pyplot.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="rainbow")
pyplot.plot(centroids[:, 0], centroids[:, 1], "x", color="black",
            markersize=15, markeredgewidth=2)
pyplot.xlabel("SepalLengthCm")
pyplot.ylabel("SepalWidthCm")
pyplot.show()

# %% Assign a new record to a cluster
print("Cluster:", model.predict([[5.3, 3.0, 4.5, 1.5]]))
