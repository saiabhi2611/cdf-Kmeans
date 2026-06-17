# K-Means Clustering with the Elbow Method

A Python script that clusters a dataset using K-Means, determines the optimal number of clusters (k) via the elbow method, and produces an elbow plot, a 2D cluster scatter plot, and a labelled CSV of the data.

## Setup

**1. Clone the repo and move into it:**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

**2. (Optional) Create a virtual environment:**

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: venv\Scripts\activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Run the script:**

```bash
python kmeans_clustering.py
```

This generates three files in the project folder: `elbow_plot.png`, `cluster_scatter_plot.png`, and `labelled_dataset.csv`.

## Dataset

The script uses the **Iris dataset**, loaded directly from `sklearn.datasets`. It's a small, publicly available tabular dataset with 150 records and 4 numeric features (sepal length, sepal width, petal length, petal width), which makes it convenient for clustering since it requires no download and has no missing values or preprocessing quirks to handle. Swap in a different dataset (e.g., Mall Customer Segmentation from Kaggle) by replacing the data-loading block at the top of the script; everything downstream works unchanged as long as the input is numeric.

## How the code works

The script runs through five stages, matching the deliverable steps:

**1. Load and scale.** The dataset is loaded into a pandas DataFrame and passed through `StandardScaler`, which centers each feature to mean 0 and standard deviation 1. This matters because K-Means uses Euclidean distance, so without scaling, features on larger numeric scales would dominate the clustering regardless of their actual importance.

**2. Compute inertia across k=2 to k=10.** For each value of k, a `KMeans` model is fit on the scaled data (with `n_init=10` so each k gets multiple random initializations, keeping the best result and avoiding poor local minima from a single unlucky start) and its inertia is recorded. Inertia is the sum of squared distances from each point to its assigned cluster centroid; it always decreases as k increases, since more clusters can only fit the data more tightly.

**3. Identify the elbow.** The script doesn't just take the inertia curve at face value; it computes the percentage drop in inertia at each step. This makes the diminishing-returns pattern explicit: a 37% drop from k=2 to k=3, then progressively smaller, more incremental gains. The k right before this flattening is chosen as the elbow. (Note: automated elbow-detection heuristics, like maximum distance from the chord connecting the first and last points, were tried but landed on k=5 here because Iris's inertia curve is smoothly convex with no sharp single bend — a good reminder that the elbow method is fundamentally a visual/diagnostic tool, not something that should be trusted blindly from a one-line formula. Manual inspection plus the percentage-drop diagnostic gave a clearer, more defensible answer.)

**4. Fit final model and save labels.** K-Means is refit with the chosen k, and a `cluster` column is added to the original (unscaled) DataFrame before saving it to `labelled_dataset.csv`. Saving unscaled values keeps the output human-readable.

**5. Visualize with PCA.** Since the dataset has 4 dimensions, it's reduced to 2 principal components with PCA purely for plotting purposes (the clustering itself was already done on the original scaled 4D data, not the PCA output). Cluster assignments are colored, and centroids are projected into the same 2D space and marked with red X's.

## Observations

Running the script on the Iris dataset produced the following inertia values:

| k | Inertia | % decrease from previous k |
|---|---------|------------------------------|
| 2 | 222.36  | — |
| 3 | 139.82  | 37.1% |
| 4 | 114.09  | 18.4% |
| 5 | 90.93   | 20.3% |
| 6 | 81.54   | 10.3% |
| 7 | 72.63   | 10.9% |
| 8 | 62.54   | 13.9% |
| 9 | 55.12   | 11.9% |
| 10| 47.39   | 14.0% |

**Optimal k = 3.** The steep 37% drop from k=2 to k=3, followed by a flattening to roughly 10-20% per step thereafter, is the classic elbow shape. This also lines up with prior domain knowledge: Iris is known to contain 3 underlying species (setosa, versicolor, virginica), even though the clustering itself is unsupervised and never sees those labels.

**Cluster sizes** at k=3 came out to 53, 50, and 47 records — close to evenly split, which is a good sign the clusters reflect real structure rather than one dominant group absorbing everything.

**Cluster separation.** In the PCA scatter plot, the first two principal components capture about 96% of total variance (73.0% + 22.9%), so the 2D visualization is a faithful representation of the actual 4D clustering, not a distorted simplification. One cluster (likely setosa) sits clearly separated from the other two on PC1, while the remaining two clusters are closer together with a small amount of overlap near the boundary — consistent with the well-known fact that versicolor and virginica are harder to tell apart than setosa is from either.

## Files

- `kmeans_clustering.py` — main script
- `requirements.txt` — dependencies
- `elbow_plot.png` — inertia vs. k, with the chosen k marked
- `cluster_scatter_plot.png` — PCA-reduced 2D scatter plot of final clusters and centroids
- `labelled_dataset.csv` — original dataset with an added `cluster` column
