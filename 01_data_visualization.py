# %% [markdown]
# # Data Visualization with Pandas and Matplotlib

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pandas.plotting import scatter_matrix

# %% Stateful approach (pyplot)
x = [-3, 5, 7]
y = [10, 2, 5]

plt.figure(figsize=(15, 3))
plt.plot(x, y)
plt.xlim(0, 10)
plt.ylim(-3, 8)
plt.xlabel("X Axis")
plt.ylabel("Y Axis")
plt.title("Line Plot")
plt.show()

# %% Stateless (object-oriented) approach
fig, ax = plt.subplots(figsize=(15, 3))
ax.plot(x, y)
ax.set_xlim(0, 10)
ax.set_ylim(-3, 8)
ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_title("Line Plot")
plt.show()

# %% Load the Iris dataset
df = pd.read_csv(Path(__file__).parent / "data" / "Iris.csv")
print(df.head())

# %% Histograms
df.hist(figsize=(12, 8))
plt.show()

# %% Density plots
df.plot(kind="density", subplots=True, layout=(2, 3), sharex=False,
        legend=True, fontsize=10, figsize=(12, 16))
plt.show()

# %% Box and whisker plots
df.plot(kind="box", subplots=True, layout=(2, 3), sharex=False,
        sharey=False, figsize=(12, 8))
plt.show()

# %% Scatter matrix
scatter_matrix(df, alpha=0.8, figsize=(9, 9))
plt.show()
