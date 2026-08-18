"""
content_based.py — Content-based filtering

Recommends movies similar to a given movie using TF-IDF vectors built from
each movie's genres + keywords, compared with cosine similarity. This is
the "if you liked X, here are similar movies" approach — it works even for
a brand-new movie with zero ratings (no cold-start problem).
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentRecommender:
    def __init__(self, movies_df: pd.DataFrame):
        self.movies_df = movies_df.reset_index(drop=True)
        # Combine genres + keywords into one "document" per movie.
        # Genres repeated 2x to weight them more heavily than free-text keywords.
        self.movies_df["soup"] = (
            (self.movies_df["genres"].str.replace("|", " ", regex=False) + " ") * 2
            + self.movies_df["keywords"]
        )
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies_df["soup"])
        self.similarity = cosine_similarity(self.tfidf_matrix)
        self.title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.movies_df["title"])
        }

    def similar_to(self, title: str, top_n: int = 5) -> pd.DataFrame:
        idx = self.title_to_index.get(title.lower())
        if idx is None:
            raise ValueError(f"Movie '{title}' not found in catalog.")

        scores = list(enumerate(self.similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        result = self.movies_df.iloc[[i for i, _ in scores]][["title", "year", "genres"]].copy()
        result["similarity"] = [round(s, 3) for _, s in scores]
        return result.reset_index(drop=True)
