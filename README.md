# Machine Learning Projects in Python

| File | Topic | Dataset |
|---|---|---|
| `01_data_visualization.py` | Pandas and Matplotlib plotting | Iris |
| `02_linear_regression.py` | Supervised learning: regression | Boston Housing |
| `03_logistic_regression.py` | Supervised learning: classification | Iris |
| `04_kmeans_clustering.py` | Unsupervised learning: clustering | Iris |

## Setup

1. The datasets are in `data/`:
   - `Iris.csv`: from scikit-learn, with two rows set to the original UCI values
   - `housing_boston.csv`: 452-row subset of https://raw.githubusercontent.com/jbrownlee/Datasets/master/housing.csv (54 high-crime rows removed)
2. Install the libraries: `pip install -r requirements.txt`
3. Run a script: `python 01_data_visualization.py`

In VS Code with the Python and Jupyter extensions, you can also run each `# %%` cell on its own.
Close each plot window to continue when running from the terminal.
