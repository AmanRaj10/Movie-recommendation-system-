"""
collaborative.py — Collaborative filtering

Two approaches, both built on the sparse user x movie ratings matrix:

1. Matrix factorization (TruncatedSVD): learns latent taste dimensions from
   the ratings matrix and predicts a rating for every user/movie pair —
   used for "recommend movies for user U" (fills in unseen ratings).

2. Item-item similarity: finds movies that tend to be rated similarly by
   the same users — used for "people who liked X also liked Y".
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeRecommender:
    def __init__(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame, n_factors: int = 15):
        self.movies_df = movies_df.reset_index(drop=True)
        self.ratings_df = ratings_df

        self.user_ids = sorted(ratings_df.user_id.unique())
        self.movie_ids = sorted(movies_df.movie_id.unique())
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}

        # Build the sparse user-item matrix (0 = not yet rated)
        matrix = np.zeros((len(self.user_ids), len(self.movie_ids)))
        for row in ratings_df.itertuples():
            matrix[self.user_index[row.user_id], self.movie_index[row.movie_id]] = row.rating
        self.raw_matrix = matrix

        # Mean-center each user's ratings (ignoring zeros) before factorizing —
        # this accounts for users who rate generously vs. harshly.
        self.user_means = np.true_divide(
            matrix.sum(axis=1), (matrix != 0).sum(axis=1),
            out=np.zeros(len(self.user_ids)), where=(matrix != 0).sum(axis=1) != 0
        )
        centered = np.where(matrix != 0, matrix - self.user_means[:, None], 0)

        n_factors = min(n_factors, min(matrix.shape) - 1)
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        latent_users = self.svd.fit_transform(centered)
        latent_movies = self.svd.components_

        self.predicted = latent_users @ latent_movies + self.user_means[:, None]
        self.predicted = np.clip(self.predicted, 1, 5)

        # Item-item similarity from the (uncentered) ratings matrix
        self.item_similarity = cosine_similarity(matrix.T)

    def recommend_for_user(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not found.")
        u_idx = self.user_index[user_id]

        already_rated = set(
            self.ratings_df.loc[self.ratings_df.user_id == user_id, "movie_id"]
        )
        scores = self.predicted[u_idx]

        candidates = [
            (m_id, scores[m_idx])
            for m_id, m_idx in self.movie_index.items()
            if m_id not in already_rated
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[:top_n]

        rows = []
        for m_id, score in top:
            title = self.movies_df.loc[self.movies_df.movie_id == m_id, "title"].values[0]
            genres = self.movies_df.loc[self.movies_df.movie_id == m_id, "genres"].values[0]
            rows.append((title, genres, round(float(score), 2)))
        return pd.DataFrame(rows, columns=["title", "genres", "predicted_rating"])

    def similar_to(self, title: str, top_n: int = 5) -> pd.DataFrame:
        match = self.movies_df.loc[self.movies_df.title.str.lower() == title.lower()]
        if match.empty:
            raise ValueError(f"Movie '{title}' not found in catalog.")
        movie_id = match.movie_id.values[0]
        m_idx = self.movie_index[movie_id]

        sims = list(enumerate(self.item_similarity[m_idx]))
        sims = sorted(sims, key=lambda x: x[1], reverse=True)
        sims = [s for s in sims if self.movie_ids[s[0]] != movie_id][:top_n]

        rows = []
        for idx, score in sims:
            m_id = self.movie_ids[idx]
            t = self.movies_df.loc[self.movies_df.movie_id == m_id, "title"].values[0]
            rows.append((t, round(float(score), 3)))
        return pd.DataFrame(rows, columns=["title", "similarity"])

    def evaluate_rmse(self, test_df: pd.DataFrame) -> float:
        """RMSE of predicted vs. actual ratings on a held-out test set."""
        errors = []
        for row in test_df.itertuples():
            if row.user_id in self.user_index and row.movie_id in self.movie_index:
                pred = self.predicted[self.user_index[row.user_id], self.movie_index[row.movie_id]]
                errors.append((pred - row.rating) ** 2)
        return float(np.sqrt(np.mean(errors))) if errors else float("nan")
