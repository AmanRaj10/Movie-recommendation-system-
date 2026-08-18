# Movie Recommendation System (Hybrid)

A hybrid recommender combining **content-based filtering** (TF-IDF over
genres/keywords) and **collaborative filtering** (matrix factorization via
SVD + item-item similarity). Ships with a built-in catalog of 60 well-known
movies and a synthetic-but-realistic ratings dataset, so it runs immediately
with no downloads or API keys.

## Setup
```bash
pip install pandas numpy scikit-learn
python main.py
```

## Files
| File | Purpose |
|---|---|
| `data.py` | Movie catalog (title/year/genres/keywords) + synthetic ratings generator |
| `content_based.py` | TF-IDF + cosine similarity → "movies similar to X" |
| `collaborative.py` | SVD matrix factorization + item-item similarity → "recommend for user U" |
| `hybrid.py` | Blends both scores into one ranked list |
| `main.py` | Demo script exercising all three approaches |

## How the pieces work
- **Content-based**: builds a "soup" of each movie's genres (weighted 2x)
  + plot keywords, vectorizes with TF-IDF, ranks by cosine similarity.
  Works even for movies with zero ratings (no cold-start problem).
- **Collaborative**: builds a sparse user × movie ratings matrix, mean-
  centers per user, factorizes with `TruncatedSVD` to learn latent taste
  dimensions, then reconstructs predicted ratings for every unseen pair.
- **Hybrid**: normalizes both scores to 0-1 and combines them with a
  tunable weight `alpha` (default 0.6 favors collaborative filtering).

## Using your own data
Replace the contents of `data.py`:
```python
MOVIES_DF = pd.read_csv("your_movies.csv")   # columns: movie_id, title, year, genres, keywords
ratings   = pd.read_csv("your_ratings.csv")  # columns: user_id, movie_id, rating
```
Or swap in the real [MovieLens](https://grouplens.org/datasets/movielens/)
dataset (`movies.csv` + `ratings.csv`) — same column shapes work directly.

## Extending it
- Add a `predicted_rating` cutoff to avoid recommending movies the model
  is unsure about
- Try `NMF` instead of `TruncatedSVD` for a non-negative factorization
- Add implicit feedback (watch time, clicks) alongside explicit ratings
- Wrap `hybrid_model.recommend_for_user()` in a small Flask/FastAPI endpoint
  to serve recommendations live
