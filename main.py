"""
main.py — Demo runner

Run this directly to see all three recommenders in action:
    python main.py

Or import the pieces into your own code:
    from data import MOVIES_DF, generate_ratings
    from content_based import ContentRecommender
    from collaborative import CollaborativeRecommender
    from hybrid import HybridRecommender
"""

from sklearn.model_selection import train_test_split

from data import MOVIES_DF, generate_ratings
from content_based import ContentRecommender
from collaborative import CollaborativeRecommender
from hybrid import HybridRecommender


def main():
    print("Generating synthetic catalog + ratings (60 movies, 300 users)...\n")
    ratings = generate_ratings(n_users=300)
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)

    content_model = ContentRecommender(MOVIES_DF)
    collab_model = CollaborativeRecommender(train, MOVIES_DF)
    hybrid_model = HybridRecommender(content_model, collab_model, train, alpha=0.6)

    # 1. Content-based: "movies similar to X"
    seed_movie = "Inception"
    print(f"CONTENT-BASED — movies similar to '{seed_movie}':")
    print(content_model.similar_to(seed_movie, top_n=5).to_string(index=False))

    # 2. Collaborative: "recommend for user U" + item-item similarity
    sample_user = ratings.user_id.iloc[0]
    print(f"\nCOLLABORATIVE FILTERING — top picks for user {sample_user}:")
    print(collab_model.recommend_for_user(sample_user, top_n=5).to_string(index=False))

    print(f"\nCOLLABORATIVE FILTERING — 'users who liked X also liked' for '{seed_movie}':")
    print(collab_model.similar_to(seed_movie, top_n=5).to_string(index=False))

    # 3. Hybrid: blended recommendations for the same user
    print(f"\nHYBRID (60% collaborative / 40% content) — top picks for user {sample_user}:")
    print(hybrid_model.recommend_for_user(sample_user, top_n=5).to_string(index=False))

    # Evaluation
    rmse = collab_model.evaluate_rmse(test)
    print(f"\nCollaborative filtering RMSE on held-out test ratings: {rmse:.3f} "
          f"(scale is 1-5 stars, lower is better)")


if __name__ == "__main__":
    main()
