"""
hybrid.py — Hybrid recommender

Blends content-based similarity and collaborative-filtering predicted
ratings into a single ranked list. This covers both weaknesses of the pure
approaches:
  - Collaborative filtering alone struggles with new/rarely-rated movies
    (cold start).
  - Content-based alone never learns from other users' taste patterns —
    it can't tell you "users like you also loved this".

Score for a candidate movie = alpha * (normalized CF predicted rating)
                             + (1 - alpha) * (avg content similarity to the
                               user's highly-rated movies)
"""

import numpy as np
import pandas as pd


class HybridRecommender:
    def __init__(self, content_model, collab_model, ratings_df: pd.DataFrame, alpha: float = 0.6):
        """
        alpha: weight on collaborative filtering (0-1).
               Higher alpha -> trust rating patterns more.
               Lower alpha  -> trust content similarity more.
        """
        self.content_model = content_model
        self.collab_model = collab_model
        self.ratings_df = ratings_df
        self.alpha = alpha

    def recommend_for_user(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        movies_df = self.collab_model.movies_df
        already_rated = set(
            self.ratings_df.loc[self.ratings_df.user_id == user_id, "movie_id"]
        )

        # CF predicted ratings for all unseen movies, normalized to 0-1
        cf_scores = {}
        if user_id in self.collab_model.user_index:
            u_idx = self.collab_model.user_index[user_id]
            preds = self.collab_model.predicted[u_idx]
            for m_id, m_idx in self.collab_model.movie_index.items():
                cf_scores[m_id] = preds[m_idx]

        # Content score: average similarity to the user's top-rated movies
        user_ratings = self.ratings_df[self.ratings_df.user_id == user_id]
        liked = user_ratings[user_ratings.rating >= 4]["movie_id"].tolist()
        liked_titles = movies_df[movies_df.movie_id.isin(liked)]["title"].tolist()

        content_scores = {m_id: 0.0 for m_id in movies_df.movie_id}
        if liked_titles:
            for t in liked_titles:
                try:
                    sims = self.content_model.similar_to(t, top_n=len(movies_df))
                except ValueError:
                    continue
                for _, row in sims.iterrows():
                    m_id = movies_df.loc[movies_df.title == row["title"], "movie_id"].values[0]
                    content_scores[m_id] = max(content_scores[m_id], row["similarity"])

        def norm(d):
            vals = np.array(list(d.values()), dtype=float)
            if vals.max() == vals.min():
                return {k: 0.5 for k in d}
            return {k: (v - vals.min()) / (vals.max() - vals.min()) for k, v in d.items()}

        cf_norm = norm(cf_scores) if cf_scores else {m: 0.5 for m in movies_df.movie_id}
        content_norm = norm(content_scores) if any(content_scores.values()) else {m: 0.5 for m in movies_df.movie_id}

        rows = []
        for m_id in movies_df.movie_id:
            if m_id in already_rated:
                continue
            score = self.alpha * cf_norm.get(m_id, 0.5) + (1 - self.alpha) * content_norm.get(m_id, 0.5)
            title = movies_df.loc[movies_df.movie_id == m_id, "title"].values[0]
            genres = movies_df.loc[movies_df.movie_id == m_id, "genres"].values[0]
            rows.append((title, genres, round(score, 3)))

        rows.sort(key=lambda x: x[2], reverse=True)
        return pd.DataFrame(rows[:top_n], columns=["title", "genres", "hybrid_score"])
