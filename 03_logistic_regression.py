# %% [markdown]
# # Supervised Learning: Logistic Regression (Iris)

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot
from pandas.plotting import scatter_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import KFold, cross_val_score, train_test_split

# %% Load the data
df = pd.read_csv(Path(__file__).parent / "data" / "Iris.csv")

# %% Check for invalid zeros and missing values
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
df[features] = df[features].replace(0, np.nan)
print(df.isnull().sum())

# %% Explore the data
print("Shape (rows, columns):", df.shape)
print(df.dtypes)
print(df.head(5))
print(df.describe())
print(df.groupby("Species").size())

# %% Histograms
df.hist(figsize=(12, 8))
pyplot.show()

# %% Density plots
df.plot(kind="density", subplots=True, layout=(2, 3), sharex=False,
        legend=True, fontsize=10, figsize=(12, 16))
pyplot.show()

# %% Box plots
df.plot(kind="box", subplots=True, layout=(2, 3), sharex=False, figsize=(12, 8))
pyplot.show()

# %% Scatter matrix
scatter_matrix(df, alpha=0.8, figsize=(15, 15))
pyplot.show()

# %% Train/test split (67% / 33%)
X = df[features].values
Y = df["Species"].values
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.33, random_state=7)

# %% Train and evaluate
model = LogisticRegression(max_iter=1000, random_state=7)
model.fit(X_train, Y_train)
print(classification_report(Y_test, model.predict(X_test)))
print(f"Accuracy: {model.score(X_test, Y_test) * 100:.3f}%")

# %% Classify a new flower
print("Prediction:", model.predict([[5.3, 3.0, 4.5, 1.5]]))

# %% 10-fold cross-validation
results = cross_val_score(model, X, Y, cv=KFold(n_splits=10), scoring="accuracy")
print(f"Cross-validation accuracy: {results.mean():.3f} ({results.std():.3f})")
