import json
import os

def md_cell(source: str):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }

def code_cell(source: str):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }

cells = []

# Title & Overview
cells.append(md_cell("""# Netflix Prize Movie Recommendation System (SVD Collaborative Filtering)

## Project Overview
This notebook builds an end-to-end **Movie Recommendation System** using the Netflix Prize dataset. It covers:
1. **Data Ingestion** — Downloading/loading the raw ratings and movie metadata (including genres).
2. **Data Preprocessing** — Transforming the raw ratings file where entries ending with `:` represent **User IDs** and subsequent numeric entries represent **Movie IDs** into a clean `(User_ID, Movie_ID, Rating)` table, and merging with movie metadata.
3. **Exploratory Data Analysis (EDA)** — Analyzing rating distributions, user activity, movie popularity, sparsity, and genre-wise trends.
4. **SVD Recommendation Engine** — Implementing **Biased SVD (Matrix Factorization via SGD)** and **Truncated SVD (`scipy.sparse.linalg.svds`)** to learn latent user/item factors.
5. **Model Evaluation** — Evaluating predictions with **RMSE**, **MAE**, **Precision@K**, **Recall@K**, and **NDCG@K**.
6. **Personalized Recommendations** — Generating Top-N tailored movie recommendations for individual users alongside their watch/rating history."""))

# 1. Environment Setup & Imports
cells.append(md_cell("""## 1. Environment Setup & Imports"""))

cells.append(code_cell("""# Uncomment if running in a fresh environment (e.g., Google Colab)
# !pip install -q gdown pandas numpy matplotlib seaborn scikit-learn scipy"""))

cells.append(code_cell("""import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.figsize"] = (11, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)"""))

# 2. Data Loading
cells.append(md_cell("""## 2. Data Loading
Load `combined_data.txt` and `movies.csv` directly using `pd.read_csv`."""))

cells.append(code_cell("""raw_ratings_df = pd.read_csv(
    "combined_data.txt",
    header=None,
    names=["ID_Col", "Rating", "Date"],
    dtype={"ID_Col": str},
    encoding="latin-1",
)

raw_movies_df = pd.read_csv(
    "movies.csv",
    encoding="latin-1",
    on_bad_lines="skip",
)

print(raw_ratings_df.shape)
print(raw_movies_df.shape)
display(raw_ratings_df.head())
display(raw_movies_df.head())"""))

# 3. Data Preprocessing
cells.append(md_cell("""## 3. Data Preprocessing
### 3.1 Parsing the Raw Ratings DataFrame
In the raw ratings file, **User IDs** and **Movie IDs** share the first column:
- Rows ending with a colon (`:`) denote a **User ID** (e.g. `1488844:`).
- Subsequent numeric rows until the next colon-terminated entry represent **Movie IDs** rated by that user, paired with the rating value (and optionally a timestamp/date).

Below, we parse `raw_ratings_df` into a structured `DataFrame` with columns `User_ID`, `Movie_ID`, and `Rating`."""))

cells.append(code_cell("""def parse_raw_ratings(raw_df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Parse raw Netflix-style ratings DataFrame where entries ending with ':' represent User_IDs
    and subsequent numeric entries represent Movie_IDs associated with that user.
    \"\"\"
    df = raw_df.copy()

    # Drop optional header row if first entry is non-numeric and not a ':' marker
    first_val = str(df["ID_Col"].iloc[0]).strip().rstrip(":")
    if not first_val.isdigit():
        df = df.iloc[1:].reset_index(drop=True)

    # Drop Date column if completely empty (e.g., 2-column ratings file)
    if "Date" in df.columns and df["Date"].isna().all():
        df = df.drop(columns=["Date"])

    # Identify rows ending with ':' (User ID markers)
    is_user_marker = df["ID_Col"].str.strip().str.endswith(":", na=False)

    # Vectorized extraction of User_IDs using forward-fill
    user_series = np.where(
        is_user_marker,
        df["ID_Col"].str.strip().str.rstrip(":"),
        np.nan,
    )
    df["User_ID"] = pd.Series(user_series).ffill()

    # Keep only actual rating rows (drop the User_ID marker rows)
    ratings_df = df.loc[~is_user_marker].copy()
    ratings_df["User_ID"] = pd.to_numeric(ratings_df["User_ID"], errors="coerce")
    ratings_df["Movie_ID"] = pd.to_numeric(ratings_df["ID_Col"], errors="coerce")
    ratings_df["Rating"] = pd.to_numeric(ratings_df["Rating"], errors="coerce")

    # Drop invalid or missing rows and cast types
    ratings_df = ratings_df.dropna(subset=["User_ID", "Movie_ID", "Rating"]).copy()
    ratings_df["User_ID"] = ratings_df["User_ID"].astype(np.int64)
    ratings_df["Movie_ID"] = ratings_df["Movie_ID"].astype(np.int64)
    ratings_df["Rating"] = ratings_df["Rating"].astype(np.float32)

    cols = ["User_ID", "Movie_ID", "Rating"]
    if "Date" in ratings_df.columns:
        ratings_df["Date"] = pd.to_datetime(ratings_df["Date"], errors="coerce")
        cols.append("Date")

    return ratings_df[cols].reset_index(drop=True)

ratings_df = parse_raw_ratings(raw_ratings_df)
print(ratings_df.shape)
ratings_df.head(10)"""))

cells.append(md_cell("""### 3.2 Cleaning Movie Metadata (Title, Year, Genre)
We standardize column names to `Movie_ID`, `Year`, `Title`, and `Genre`, and handle missing values or headerless files."""))

cells.append(code_cell("""def clean_movies_metadata(raw_df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Standardize and clean movie metadata (Movie_ID, Year, Title, Genre).\"\"\"
    df = raw_df.copy()

    # Standardize column names flexibly
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if "movie" in cl and "id" in cl or cl in ("id", "movieid", "movie_id"):
            col_map[c] = "Movie_ID"
        elif "year" in cl or "release" in cl:
            col_map[c] = "Year"
        elif "title" in cl or "name" in cl:
            col_map[c] = "Title"
        elif "genre" in cl:
            col_map[c] = "Genre"

    df = df.rename(columns=col_map)

    # Fallback if file had no header
    if "Movie_ID" not in df.columns:
        df = pd.read_csv(
            "movies.csv",
            header=None,
            encoding="latin-1",
            on_bad_lines="skip",
        )
        default_cols = ["Movie_ID", "Year", "Title", "Genre"][: df.shape[1]]
        df.columns = default_cols + [f"Extra_{i}" for i in range(df.shape[1] - len(default_cols))]

    df["Movie_ID"] = pd.to_numeric(df["Movie_ID"], errors="coerce")
    df = df.dropna(subset=["Movie_ID"]).copy()
    df["Movie_ID"] = df["Movie_ID"].astype(np.int64)

    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    if "Title" in df.columns:
        df = df.dropna(subset=["Title"]).copy()
        df["Title"] = df["Title"].astype(str).str.strip()
        df = df[df["Title"] != ""]
    if "Genre" in df.columns:
        df["Genre"] = df["Genre"].fillna("Unknown").astype(str).str.strip()
    else:
        df["Genre"] = "Unknown"

    return df.drop_duplicates(subset=["Movie_ID"]).reset_index(drop=True)

movies_df = clean_movies_metadata(raw_movies_df)
print(movies_df.shape)
movies_df.head(10)"""))

cells.append(code_cell("""# Align IDs with movies_df: if colon-delimited IDs match movies.csv better than row IDs, swap them
movie_id_set = set(movies_df["Movie_ID"])
if ratings_df["User_ID"].isin(movie_id_set).sum() > ratings_df["Movie_ID"].isin(movie_id_set).sum():
    print("Detected colon-delimited IDs as Movie_IDs (matching movies.csv); swapping User_ID and Movie_ID.")
    ratings_df = ratings_df.rename(columns={"User_ID": "Movie_ID", "Movie_ID": "User_ID"})

# Data Quality Check & Merge
print("Missing values in ratings_df:")
print(ratings_df.isna().sum())
print("\\nMissing values in movies_df:")
print(movies_df.isna().sum())

# Remove duplicate (User_ID, Movie_ID) pairs if any, keeping the latest
ratings_df = ratings_df.drop_duplicates(subset=["User_ID", "Movie_ID"], keep="last").reset_index(drop=True)

# Merge ratings with movie metadata for EDA
full_df = ratings_df.merge(movies_df, on="Movie_ID", how="left")
full_df["Title"] = full_df["Title"].fillna("Unknown Title")
full_df["Genre"] = full_df["Genre"].fillna("Unknown")

n_users = ratings_df["User_ID"].nunique()
n_movies = ratings_df["Movie_ID"].nunique()
n_ratings = len(ratings_df)
sparsity = 1.0 - (n_ratings / (n_users * n_movies))

print(f"\\nUnique Users  : {n_users:,}")
print(f"Unique Movies : {n_movies:,}")
print(f"Total Ratings : {n_ratings:,}")
print(f"Matrix Sparsity: {sparsity:.4%}")"""))

# 4. Exploratory Data Analysis (EDA)
cells.append(md_cell("""## 4. Exploratory Data Analysis (EDA)
We examine:
1. **Rating Distribution** — How ratings (1 to 5) are distributed across the dataset.
2. **User Behavior** — Number of ratings per user and user average rating tendencies.
3. **Movie Popularity** — Most frequently rated movies and highest-rated movies (with minimum support).
4. **Genre-wise Trends** — Popularity and average rating across genres."""))

cells.append(code_cell("""# 4.1 Rating Distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

rating_counts = ratings_df["Rating"].value_counts().sort_index()
sns.barplot(x=rating_counts.index, y=rating_counts.values, ax=axes[0], palette="viridis")
axes[0].set_title("Distribution of Movie Ratings")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Count")
for i, v in enumerate(rating_counts.values):
    axes[0].text(i, v, f"{v:,}\\n({v/n_ratings:.1%})", ha="center", va="bottom", fontsize=9)

# Ratings per User (log scale)
user_counts = ratings_df.groupby("User_ID")["Rating"].count()
sns.histplot(user_counts, bins=50, log_scale=(True, True), ax=axes[1], color="#2b8cbe")
axes[1].set_title("Ratings per User (Log-Log Scale)")
axes[1].set_xlabel("Number of Ratings Given by User")
axes[1].set_ylabel("Number of Users")

plt.tight_layout()
plt.show()

print("Rating Summary Statistics:")
print(ratings_df["Rating"].describe().round(3))"""))

cells.append(code_cell("""# 4.2 User Behavior & Movie Popularity
user_stats = ratings_df.groupby("User_ID")["Rating"].agg(["count", "mean"])
movie_stats = full_df.groupby(["Movie_ID", "Title"])["Rating"].agg(["count", "mean"]).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.histplot(user_stats["mean"], bins=30, kde=True, ax=axes[0], color="#41ab5d")
axes[0].set_title("Distribution of User Average Ratings")
axes[0].set_xlabel("User Mean Rating")
axes[0].set_ylabel("Number of Users")

sns.histplot(movie_stats["count"], bins=50, log_scale=(True, True), ax=axes[1], color="#fe9929")
axes[1].set_title("Ratings per Movie (Long-Tail Popularity)")
axes[1].set_xlabel("Number of Ratings per Movie")
axes[1].set_ylabel("Number of Movies")

plt.tight_layout()
plt.show()

print("Top 10 Most-Rated Movies:")
display_cols = ["Movie_ID", "Title", "count", "mean"]
print(movie_stats.sort_values("count", ascending=False).head(10)[display_cols].to_string(index=False))

min_votes = max(10, int(movie_stats["count"].quantile(0.75)))
print(f"\\nTop 10 Highest-Rated Movies (with >= {min_votes} ratings):")
print(
    movie_stats[movie_stats["count"] >= min_votes]
    .sort_values(["mean", "count"], ascending=[False, False])
    .head(10)[display_cols]
    .to_string(index=False)
)"""))

cells.append(code_cell("""# 4.3 Genre-wise Trends
# Split multi-genre strings (e.g., "Action|Adventure" or "Action, Adventure") if present
genre_df = full_df.copy()
genre_df["Genre_List"] = genre_df["Genre"].str.split(r"\\s*[|,/]\\s*")
genre_exploded = genre_df.explode("Genre_List")
genre_exploded["Genre_List"] = genre_exploded["Genre_List"].str.strip()
genre_exploded = genre_exploded[genre_exploded["Genre_List"] != ""]

genre_stats = (
    genre_exploded.groupby("Genre_List")["Rating"]
    .agg(rating_count="count", mean_rating="mean")
    .sort_values("rating_count", ascending=False)
)

top_genres = genre_stats.head(15)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(y=top_genres.index, x=top_genres["rating_count"], ax=axes[0], palette="mako")
axes[0].set_title("Top 15 Genres by Total Rating Count")
axes[0].set_xlabel("Number of Ratings")
axes[0].set_ylabel("Genre")

top_by_mean = top_genres.sort_values("mean_rating", ascending=False)
sns.barplot(y=top_by_mean.index, x=top_by_mean["mean_rating"], ax=axes[1], palette="crest")
axes[1].set_title("Average Rating Across Top 15 Genres")
axes[1].set_xlabel("Average Rating")
axes[1].set_ylabel("")
axes[1].set_xlim(0, 5.2)

plt.tight_layout()
plt.show()

print("Genre Summary (Top 15):")
print(top_genres.round(3))"""))

# 5. Data Filtering & Train/Test Split
cells.append(md_cell("""## 5. Data Filtering & Train/Test Split
To reduce cold-start noise and keep matrix factorization computationally efficient:
- We filter out extremely sparse users/movies using configurable minimum-interaction thresholds (`MIN_USER_RATINGS`, `MIN_MOVIE_RATINGS`).
- We split the filtered dataset into **80% Training** and **20% Testing** sets."""))

cells.append(code_cell("""MIN_MOVIE_RATINGS = 5
MIN_USER_RATINGS = 5

movie_counts = ratings_df["Movie_ID"].value_counts()
active_movies = movie_counts[movie_counts >= MIN_MOVIE_RATINGS].index

user_counts = ratings_df["User_ID"].value_counts()
active_users = user_counts[user_counts >= MIN_USER_RATINGS].index

filtered_df = ratings_df[
    ratings_df["Movie_ID"].isin(active_movies) & ratings_df["User_ID"].isin(active_users)
].copy().reset_index(drop=True)

# Fallback if dataset is very small and thresholds filter too aggressively
if len(filtered_df) < 100:
    print("Dataset is small; keeping all ratings without filtering.")
    filtered_df = ratings_df.copy().reset_index(drop=True)

print(filtered_df.shape)

# Map User_ID and Movie_ID to contiguous 0-based indices for matrix factorization
unique_users = np.sort(filtered_df["User_ID"].unique())
unique_movies = np.sort(filtered_df["Movie_ID"].unique())

user_to_idx = {uid: i for i, uid in enumerate(unique_users)}
movie_to_idx = {mid: i for i, mid in enumerate(unique_movies)}
idx_to_user = {i: uid for uid, i in user_to_idx.items()}
idx_to_movie = {i: mid for mid, i in movie_to_idx.items()}

filtered_df["u_idx"] = filtered_df["User_ID"].map(user_to_idx)
filtered_df["m_idx"] = filtered_df["Movie_ID"].map(movie_to_idx)

train_df, test_df = train_test_split(filtered_df, test_size=0.2, random_state=RANDOM_STATE)
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(train_df.shape, test_df.shape)"""))

# 6. SVD Recommendation Model
cells.append(md_cell("""## 6. SVD Recommendation Engine
We implement **Biased SVD (Matrix Factorization via Stochastic Gradient Descent)** — the classic Netflix Prize SVD formulation:

$$\\hat{r}_{ui} = \\mu + b_u + b_i + p_u^T q_i$$

where:
- $\\mu$ is the global average rating,
- $b_u$ and $b_i$ are user and movie bias terms,
- $p_u \\in \\mathbb{R}^k$ and $q_i \\in \\mathbb{R}^k$ are $k$-dimensional latent factor vectors learned by minimizing regularized squared error:

$$\\min \\sum_{(u, i) \\in \\mathcal{K}} (r_{ui} - \\hat{r}_{ui})^2 + \\lambda (b_u^2 + b_i^2 + \\|p_u\\|^2 + \\|q_i\\|^2)$$

We also compare against a **Truncated SVD (`scipy.sparse.linalg.svds`)** baseline."""))

cells.append(code_cell("""class BiasedSVD:
    \"\"\"
    Collaborative Filtering via Biased Singular Value Decomposition (FunkSVD with SGD).
    \"\"\"
    def __init__(
        self,
        n_factors: int = 50,
        n_epochs: int = 20,
        lr: float = 0.007,
        reg: float = 0.05,
        min_rating: float = 1.0,
        max_rating: float = 5.0,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.random_state = random_state

    def fit(self, train_df: pd.DataFrame, n_users: int, n_movies: int, val_df: pd.DataFrame = None):
        rng = np.random.default_rng(self.random_state)
        self.global_mean = float(train_df["Rating"].mean())
        self.bu = np.zeros(n_users, dtype=np.float64)
        self.bi = np.zeros(n_movies, dtype=np.float64)
        self.P = rng.normal(0.0, 0.1, size=(n_users, self.n_factors))
        self.Q = rng.normal(0.0, 0.1, size=(n_movies, self.n_factors))

        u_arr = train_df["u_idx"].to_numpy()
        m_arr = train_df["m_idx"].to_numpy()
        r_arr = train_df["Rating"].to_numpy(dtype=np.float64)

        self.history = {"epoch": [], "train_rmse": [], "val_rmse": []}

        for epoch in range(1, self.n_epochs + 1):
            perm = rng.permutation(len(r_arr))
            sq_err = 0.0
            for idx in perm:
                u = u_arr[idx]
                i = m_arr[idx]
                r = r_arr[idx]

                pred = self.global_mean + self.bu[u] + self.bi[i] + np.dot(self.P[u], self.Q[i])
                err = r - pred
                sq_err += err * err

                # SGD updates
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])

                p_u = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * p_u - self.reg * self.Q[i])

            train_rmse = np.sqrt(sq_err / len(r_arr))
            self.history["epoch"].append(epoch)
            self.history["train_rmse"].append(train_rmse)

            if val_df is not None:
                val_preds = self.predict_batch(val_df["u_idx"].to_numpy(), val_df["m_idx"].to_numpy())
                val_rmse = np.sqrt(mean_squared_error(val_df["Rating"].to_numpy(), val_preds))
                self.history["val_rmse"].append(val_rmse)
                if epoch % 5 == 0 or epoch == 1 or epoch == self.n_epochs:
                    print(f"Epoch {epoch:02d}/{self.n_epochs} | Train RMSE: {train_rmse:.4f} | Val RMSE: {val_rmse:.4f}")
            else:
                if epoch % 5 == 0 or epoch == 1 or epoch == self.n_epochs:
                    print(f"Epoch {epoch:02d}/{self.n_epochs} | Train RMSE: {train_rmse:.4f}")

        return self

    def predict_batch(self, u_indices: np.ndarray, m_indices: np.ndarray) -> np.ndarray:
        preds = (
            self.global_mean
            + self.bu[u_indices]
            + self.bi[m_indices]
            + np.sum(self.P[u_indices] * self.Q[m_indices], axis=1)
        )
        return np.clip(preds, self.min_rating, self.max_rating)

    def predict_user_all_movies(self, u_idx: int) -> np.ndarray:
        preds = self.global_mean + self.bu[u_idx] + self.bi + self.Q @ self.P[u_idx]
        return np.clip(preds, self.min_rating, self.max_rating)"""))

cells.append(code_cell("""# Train Biased SVD Model
n_u = len(unique_users)
n_m = len(unique_movies)
n_factors = min(50, max(2, min(n_u, n_m) - 1))

svd_model = BiasedSVD(
    n_factors=n_factors,
    n_epochs=20,
    lr=0.007,
    reg=0.05,
    random_state=RANDOM_STATE,
)
svd_model.fit(train_df, n_users=n_u, n_movies=n_m, val_df=test_df)

# Plot Training vs Validation RMSE Curve
plt.figure(figsize=(9, 4.5))
plt.plot(svd_model.history["epoch"], svd_model.history["train_rmse"], marker="o", label="Train RMSE")
plt.plot(svd_model.history["epoch"], svd_model.history["val_rmse"], marker="s", label="Test RMSE")
plt.title("Biased SVD Convergence (RMSE per Epoch)")
plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.legend()
plt.tight_layout()
plt.show()"""))

cells.append(code_cell("""# Baseline Comparison: Mean-Centered Truncated SVD (scipy.sparse.linalg.svds)
user_means = train_df.groupby("u_idx")["Rating"].mean().reindex(range(n_u), fill_value=train_df["Rating"].mean()).to_numpy()
centered_ratings = train_df["Rating"].to_numpy() - user_means[train_df["u_idx"].to_numpy()]

R_sparse = csr_matrix(
    (centered_ratings, (train_df["u_idx"].to_numpy(), train_df["m_idx"].to_numpy())),
    shape=(n_u, n_m),
    dtype=np.float64,
)

k_trunc = min(30, max(1, min(n_u, n_m) - 2))
U, sigma, Vt = svds(R_sparse, k=k_trunc)
U_sigma = U * sigma

test_u = test_df["u_idx"].to_numpy()
test_m = test_df["m_idx"].to_numpy()
trunc_preds = user_means[test_u] + np.sum(U_sigma[test_u] * Vt[:, test_m].T, axis=1)
trunc_preds = np.clip(trunc_preds, 1.0, 5.0)"""))

# 7. Model Evaluation
cells.append(md_cell("""## 7. Model Evaluation
We evaluate both models on the held-out test set using:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **Ranking Metrics at K=10**: **Precision@10**, **Recall@10**, and **NDCG@10** (treating test ratings $\\ge 4.0$ as relevant)."""))

cells.append(code_cell("""y_true = test_df["Rating"].to_numpy()
biased_preds = svd_model.predict_batch(test_df["u_idx"].to_numpy(), test_df["m_idx"].to_numpy())

results = pd.DataFrame([
    {
        "Model": "Biased SVD (FunkSVD)",
        "RMSE": np.sqrt(mean_squared_error(y_true, biased_preds)),
        "MAE": mean_absolute_error(y_true, biased_preds),
    },
    {
        "Model": f"Truncated SVD (k={k_trunc})",
        "RMSE": np.sqrt(mean_squared_error(y_true, trunc_preds)),
        "MAE": mean_absolute_error(y_true, trunc_preds),
    },
])
print("Rating Prediction Performance:")
print(results.to_string(index=False))"""))

cells.append(code_cell("""def evaluate_ranking_metrics(
    model: BiasedSVD,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    rel_threshold: float = 4.0,
    max_users: int = 500,
):
    \"\"\"Compute Precision@K, Recall@K, and NDCG@K across test users.\"\"\"
    train_seen = train_df.groupby("u_idx")["m_idx"].apply(set).to_dict()
    test_grouped = test_df.groupby("u_idx")

    precisions, recalls, ndcgs = [], [], []
    eval_users = list(test_grouped.groups.keys())[:max_users]

    for u in eval_users:
        user_test = test_grouped.get_group(u)
        relevant = set(user_test.loc[user_test["Rating"] >= rel_threshold, "m_idx"])
        if not relevant:
            continue

        scores = model.predict_user_all_movies(u)
        seen = train_seen.get(u, set())
        if seen:
            scores[list(seen)] = -np.inf

        top_k_items = np.argpartition(scores, -k)[-k:]
        top_k_items = top_k_items[np.argsort(scores[top_k_items])[::-1]]

        hits = [1 if item in relevant else 0 for item in top_k_items]
        n_hits = sum(hits)

        precisions.append(n_hits / k)
        recalls.append(n_hits / len(relevant))

        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(relevant), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"Precision@{k}": np.mean(precisions) if precisions else 0.0,
        f"Recall@{k}": np.mean(recalls) if recalls else 0.0,
        f"NDCG@{k}": np.mean(ndcgs) if ndcgs else 0.0,
        "Evaluated Users": len(precisions),
    }

ranking_metrics = evaluate_ranking_metrics(svd_model, train_df, test_df, k=10, rel_threshold=4.0)
print("\\nTop-10 Ranking Metrics (Biased SVD):")
for metric_name, val in ranking_metrics.items():
    print(f" - {metric_name}: {val:.4f}" if isinstance(val, float) else f" - {metric_name}: {val}")"""))

# 8. Personalized Movie Recommendations
cells.append(md_cell("""## 8. Personalized Movie Recommendations
Finally, we build a `recommend_movies(user_id, n=10)` function that:
1. Displays the user's top-rated movies from their historical interactions.
2. Predicts ratings for all unseen movies using the trained Biased SVD model.
3. Returns the **Top-N recommended movies** with their predicted ratings, release year, and genre."""))

cells.append(code_cell("""def recommend_movies(user_id: int, n: int = 10, show_history: bool = True) -> pd.DataFrame:
    \"\"\"Generate Top-N personalized movie recommendations for a given User_ID.\"\"\"
    if user_id not in user_to_idx:
        raise ValueError(f"User_ID {user_id} not found in filtered training set.")

    u_idx = user_to_idx[user_id]
    user_history = filtered_df[filtered_df["User_ID"] == user_id]
    seen_m_indices = set(user_history["m_idx"])

    if show_history:
        hist_merged = (
            user_history.merge(movies_df, on="Movie_ID", how="left")
            .fillna({"Title": "Unknown Title", "Genre": "Unknown"})
            .sort_values("Rating", ascending=False)
            .head(5)
        )
        print(f"=== User {user_id} | Top Historically Rated Movies ===")
        hist_cols = [c for c in ["Movie_ID", "Title", "Year", "Genre", "Rating"] if c in hist_merged.columns]
        print(hist_merged[hist_cols].to_string(index=False))
        print()

    # Predict scores for all movies and mask already-seen movies
    all_preds = svd_model.predict_user_all_movies(u_idx)
    if seen_m_indices:
        all_preds[list(seen_m_indices)] = -np.inf

    top_indices = np.argpartition(all_preds, -n)[-n:]
    top_indices = top_indices[np.argsort(all_preds[top_indices])[::-1]]

    rec_df = (
        pd.DataFrame({
            "Movie_ID": [idx_to_movie[i] for i in top_indices],
            "Predicted_Rating": np.round(all_preds[top_indices], 3),
        })
        .merge(movies_df, on="Movie_ID", how="left")
        .fillna({"Title": "Unknown Title", "Genre": "Unknown"})
    )

    rec_cols = [c for c in ["Movie_ID", "Title", "Year", "Genre", "Predicted_Rating"] if c in rec_df.columns]
    return rec_df[rec_cols]

# Prompt for User_ID input with validation loop
min_uid, max_uid = int(unique_users.min()), int(unique_users.max())
sample_users = filtered_df["User_ID"].value_counts().head(5).index.tolist()
print(f"Valid User_ID range: {min_uid}-{max_uid} (sample IDs: {sample_users})")

while True:
    user_input = input(f"Enter User_ID ({min_uid}-{max_uid}): ").strip()
    try:
        target_user_id = int(user_input)
        if target_user_id in user_to_idx:
            break
        print(f"Invalid User_ID {target_user_id}. Please enter a valid ID in range {min_uid}-{max_uid}.")
    except ValueError:
        print(f"Invalid input. Please enter a numeric User_ID in range {min_uid}-{max_uid}.")

recommendations = recommend_movies(target_user_id, n=10)
print(f"=== Top 10 Personalized Recommendations for User {target_user_id} ===")
recommendations"""))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = "/Users/omkaarsandhibigraha/.gemini/antigravity/scratch/netflix-movie-recommendation/netflix_movie_recommendation_svd.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully wrote {out_path} with {len(cells)} cells.")
