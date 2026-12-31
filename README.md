# Netflix Movie Recommendation System (SVD Collaborative Filtering)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omkaar-sandhibigraha/netflix-movie-recommendation/blob/main/Netflix_Movie_Recommendation_SVD.ipynb)

An end-to-end collaborative filtering movie recommendation engine built on the Netflix Prize dataset using **Biased SVD (FunkSVD via SGD)** and **Truncated SVD** (`scipy.sparse.linalg.svds`).

## Key Results
- **Dataset:** `5,298,780` ratings across `407,946` users and `1,073` movies (`98.79%` matrix sparsity).
- **Biased SVD (FunkSVD):** Validation **RMSE = 0.9301**, **MAE = 0.7320**
- **Truncated SVD ($k=30$):** Validation **RMSE = 1.0015**, **MAE = 0.7907**
- **Top-10 Ranking Evaluation (430 users):** Precision@10 = `0.0065`, Recall@10 = `0.0243`, NDCG@10 = `0.0133`

## Pipeline Overview
1. **Data Ingestion & Parsing:** Parses colon-delimited raw rating streams into a structured `(User_ID, Movie_ID, Rating)` DataFrame merged with `movies.csv` metadata.
2. **Exploratory Data Analysis:** Analyzes rating distributions, user activity, movie popularity, sparsity, and genre-wise trends.
3. **Matrix Factorization:** Trains Biased SVD via Stochastic Gradient Descent (20 epochs) and benchmarks against Truncated SVD.
4. **Personalized Recommendations:** Generates Top-N movie recommendations for individual users alongside their rating history.

## How to Run
Developed and executed in **Google Colab** (click the **Open In Colab** badge above), or run locally:
```bash
pip install -r requirements.txt
jupyter notebook Netflix_Movie_Recommendation_SVD.ipynb
```
*(Place `combined_data_1.txt` and `movies.csv` from the Netflix Prize dataset in the project root before running.)*
