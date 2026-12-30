# %% [markdown]
# # Supervised Learning: Linear Regression (Boston Housing)

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot
from pandas.plotting import scatter_matrix
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split

# %% Load the data
filename = Path(__file__).parent / "data" / "housing_boston.csv"
names = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD",
         "TAX", "PTRATIO", "B", "LSTAT", "MEDV"]
df = pd.read_csv(filename, names=names)

# %% Check for invalid zeros and missing values
df[["RM", "PTRATIO", "MEDV"]] = df[["RM", "PTRATIO", "MEDV"]].replace(0, np.nan)
print(df.isnull().sum())

# %% Select columns and explore
features = ["RM", "AGE", "DIS", "RAD", "PTRATIO"]
df2 = df[features + ["MEDV"]]
print(df2.shape)
print(df2.dtypes)
print(df2.head(5))
print(df2.describe())

# %% Histograms
df2.hist(figsize=(12, 8))
pyplot.show()

# %% Density plots
df2.plot(kind="density", subplots=True, layout=(2, 3), sharex=False,
         legend=True, fontsize=10, figsize=(12, 16))
pyplot.show()

# %% Box plots
df2.plot(kind="box", subplots=True, layout=(2, 3), sharex=False, figsize=(12, 8))
pyplot.show()

# %% Scatter matrix
scatter_matrix(df2, alpha=0.8, figsize=(15, 15))
pyplot.show()

# %% Train/test split (67% / 33%)
X = df2[features].values
Y = df2["MEDV"].values
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.33, random_state=7)

# %% Train the model
model = LinearRegression()
model.fit(X_train, Y_train)
print("Intercept:", model.intercept_)
for name, coefficient in zip(features, model.coef_):
    print(f"{name}: {coefficient:.4f}")

# %% R-squared on the test data
print("R-squared:", model.score(X_test, Y_test))

# %% Predict a new record (RM, AGE, DIS, RAD, PTRATIO)
print("Predicted MEDV ($1000s):", model.predict([[10, 15, 25, 5, 16]]))

# %% 10-fold cross-validation
results = cross_val_score(model, X, Y, cv=KFold(n_splits=10),
                          scoring="neg_mean_squared_error")
print("Average negative MSE:", results.mean())
