"""
data.py — Movie catalog + synthetic ratings generator

Ships with a built-in catalog of 60 well-known movies (real titles/genres/years)
so the whole project runs immediately with no downloads. Ratings are
synthetically generated but NOT random noise — each synthetic user gets a
genre-preference profile, so the collaborative-filtering signal is realistic
and the recommendations actually make sense.

Swap in your own data later by replacing MOVIES and calling
generate_ratings() with your own ratings DataFrame (or loading MovieLens's
movies.csv / ratings.csv into the same shape).
"""

import numpy as np
import pandas as pd

MOVIES = [
    # (movie_id, title, year, genres, keywords)
    (1, "The Shawshank Redemption", 1994, "Drama", "prison hope friendship redemption"),
    (2, "The Godfather", 1972, "Crime|Drama", "mafia family power loyalty"),
    (3, "The Dark Knight", 2008, "Action|Crime|Drama", "batman joker gotham heroism"),
    (4, "Pulp Fiction", 1994, "Crime|Drama", "nonlinear hitman diner dialogue"),
    (5, "Forrest Gump", 1994, "Drama|Romance", "vietnam love destiny simplicity"),
    (6, "Inception", 2010, "Action|Sci-Fi|Thriller", "dreams heist subconscious layers"),
    (7, "The Matrix", 1999, "Action|Sci-Fi", "simulation rebellion kung-fu reality"),
    (8, "Interstellar", 2014, "Adventure|Drama|Sci-Fi", "space time wormhole family"),
    (9, "Fight Club", 1999, "Drama", "identity anarchy insomnia consumerism"),
    (10, "Goodfellas", 1990, "Biography|Crime|Drama", "mafia rise fall betrayal"),
    (11, "The Lord of the Rings: The Fellowship of the Ring", 2001, "Adventure|Fantasy", "quest ring hobbit fellowship"),
    (12, "Star Wars: A New Hope", 1977, "Adventure|Fantasy|Sci-Fi", "rebellion jedi empire space"),
    (13, "Se7en", 1995, "Crime|Drama|Mystery", "serial-killer detective sins dark"),
    (14, "The Silence of the Lambs", 1991, "Crime|Drama|Thriller", "fbi serial-killer psychological"),
    (15, "Saving Private Ryan", 1998, "Drama|War", "wwii rescue brotherhood sacrifice"),
    (16, "The Green Mile", 1999, "Crime|Drama|Fantasy", "prison miracle death-row supernatural"),
    (17, "Gladiator", 2000, "Action|Adventure|Drama", "rome revenge arena honor"),
    (18, "The Departed", 2006, "Crime|Drama|Thriller", "undercover boston mob betrayal"),
    (19, "Whiplash", 2014, "Drama|Music", "jazz drumming obsession mentor"),
    (20, "The Prestige", 2006, "Drama|Mystery|Sci-Fi", "magicians rivalry illusion obsession"),
    (21, "Parasite", 2019, "Drama|Thriller", "class inequality family scheme"),
    (22, "Get Out", 2017, "Horror|Mystery|Thriller", "race horror hypnosis satire"),
    (23, "La La Land", 2016, "Comedy|Drama|Music", "jazz romance hollywood dreams"),
    (24, "Titanic", 1997, "Drama|Romance", "ship disaster love class"),
    (25, "Avatar", 2009, "Action|Adventure|Sci-Fi", "pandora nature colonization alien"),
    (26, "Jurassic Park", 1993, "Adventure|Sci-Fi|Thriller", "dinosaurs island survival science"),
    (27, "The Lion King", 1994, "Animation|Adventure|Drama", "pride africa coming-of-age family"),
    (28, "Toy Story", 1995, "Animation|Adventure|Comedy", "toys friendship childhood adventure"),
    (29, "Finding Nemo", 2003, "Animation|Adventure|Comedy", "ocean father-son fish journey"),
    (30, "Up", 2009, "Animation|Adventure|Comedy", "balloons grief adventure friendship"),
    (31, "WALL-E", 2008, "Animation|Adventure|Sci-Fi", "robot earth love environment"),
    (32, "Coco", 2017, "Animation|Adventure|Family", "mexico music afterlife family"),
    (33, "Spirited Away", 2001, "Animation|Adventure|Family", "spirits bathhouse magic coming-of-age"),
    (34, "The Grand Budapest Hotel", 2014, "Adventure|Comedy|Drama", "hotel concierge whimsy caper"),
    (35, "Django Unchained", 2012, "Drama|Western", "slavery bounty-hunter revenge western"),
    (36, "Inglourious Basterds", 2009, "Adventure|Drama|War", "wwii revenge nazis cinema"),
    (37, "Kill Bill: Vol. 1", 2003, "Action|Crime|Thriller", "revenge assassin sword bride"),
    (38, "No Country for Old Men", 2007, "Crime|Drama|Thriller", "cartel chase morality violence"),
    (39, "There Will Be Blood", 2007, "Drama", "oil ambition greed isolation"),
    (40, "The Social Network", 2010, "Biography|Drama", "facebook lawsuit ambition betrayal"),
    (41, "Her", 2013, "Drama|Romance|Sci-Fi", "ai loneliness love technology"),
    (42, "Eternal Sunshine of the Spotless Mind", 2004, "Drama|Romance|Sci-Fi", "memory heartbreak erasure love"),
    (43, "Blade Runner 2049", 2017, "Action|Drama|Sci-Fi", "replicants identity dystopia noir"),
    (44, "Mad Max: Fury Road", 2015, "Action|Adventure|Sci-Fi", "wasteland chase survival rebellion"),
    (45, "John Wick", 2014, "Action|Crime|Thriller", "assassin revenge dog underworld"),
    (46, "The Wolf of Wall Street", 2013, "Biography|Comedy|Crime", "stockbroker excess fraud greed"),
    (47, "Casino Royale", 2006, "Action|Adventure|Thriller", "bond spy poker mi6"),
    (48, "Skyfall", 2012, "Action|Adventure|Thriller", "bond mi6 cyberterror loyalty"),
    (49, "The Avengers", 2012, "Action|Adventure|Sci-Fi", "superheroes team alien-invasion marvel"),
    (50, "Guardians of the Galaxy", 2014, "Action|Adventure|Comedy", "space outlaws team humor marvel"),
    (51, "Black Panther", 2018, "Action|Adventure|Sci-Fi", "wakanda superhero legacy africa"),
    (52, "Spider-Man: Into the Spider-Verse", 2018, "Animation|Action|Adventure", "multiverse superhero animation teen"),
    (53, "Coraline", 2009, "Animation|Family|Fantasy", "otherworld buttons stop-motion creepy"),
    (54, "The Sixth Sense", 1999, "Drama|Mystery|Thriller", "ghosts twist child psychologist"),
    (55, "Memento", 2000, "Mystery|Thriller", "amnesia revenge nonlinear tattoos"),
    (56, "Shutter Island", 2010, "Mystery|Thriller", "asylum detective conspiracy twist"),
    (57, "A Quiet Place", 2018, "Drama|Horror|Sci-Fi", "silence monsters family survival"),
    (58, "Hereditary", 2018, "Drama|Horror|Mystery", "family cult grief supernatural"),
    (59, "Knives Out", 2019, "Comedy|Crime|Mystery", "whodunit family inheritance detective"),
    (60, "Everything Everywhere All at Once", 2022, "Action|Adventure|Comedy", "multiverse family identity chaos"),
]

MOVIES_DF = pd.DataFrame(MOVIES, columns=["movie_id", "title", "year", "genres", "keywords"])

ALL_GENRES = sorted({g for row in MOVIES_DF["genres"] for g in row.split("|")})


def generate_ratings(n_users=300, seed=42):
    """
    Generates a synthetic (user_id, movie_id, rating) table.

    Each synthetic user gets a random affinity score per genre. A user's
    expected rating for a movie is the average affinity across that movie's
    genres, plus noise. Each user rates a random subset of movies (sparse,
    like real data), so collaborative filtering has real signal to find.
    """
    rng = np.random.default_rng(seed)
    genre_affinity = rng.normal(loc=3.4, scale=1.1, size=(n_users, len(ALL_GENRES)))
    genre_affinity = np.clip(genre_affinity, 1, 5)
    genre_index = {g: i for i, g in enumerate(ALL_GENRES)}

    records = []
    for user_id in range(1, n_users + 1):
        n_rated = rng.integers(8, 25)  # sparse: each user rates 8-24 of the 60 movies
        rated_movies = rng.choice(MOVIES_DF["movie_id"].values, size=n_rated, replace=False)
        for movie_id in rated_movies:
            genres = MOVIES_DF.loc[MOVIES_DF.movie_id == movie_id, "genres"].values[0].split("|")
            base = np.mean([genre_affinity[user_id - 1, genre_index[g]] for g in genres])
            noise = rng.normal(0, 0.6)
            rating = int(np.clip(round(base + noise), 1, 5))
            records.append((user_id, int(movie_id), rating))

    return pd.DataFrame(records, columns=["user_id", "movie_id", "rating"])


if __name__ == "__main__":
    ratings = generate_ratings()
    print(MOVIES_DF.head())
    print(f"\nGenerated {len(ratings)} ratings from {ratings.user_id.nunique()} users "
          f"across {ratings.movie_id.nunique()} movies.")
