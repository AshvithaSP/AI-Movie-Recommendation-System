import requests
import pandas as pd
import ast

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------
# Load Dataset
# ------------------------------

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id"
)

# Keep all columns required for recommendation and movie details
movies = movies[
    [
        "movie_id",
        "title_x",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew",
        "vote_average",
        "release_date",
        "runtime",
        "original_language"
    ]
]

movies.dropna(inplace=True)

# ------------------------------
# Helper Functions
# ------------------------------

def convert(text):
    L = []

    for i in ast.literal_eval(text):
        L.append(i["name"])

    return L


def convert3(text):
    L = []
    counter = 0

    for i in ast.literal_eval(text):
        if counter < 3:
            L.append(i["name"])
            counter += 1
        else:
            break

    return L


def fetch_director(text):
    L = []

    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            L.append(i["name"])
            break

    return L

# ------------------------------
# Feature Engineering
# ------------------------------

movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(convert3)
movies["crew"] = movies["crew"].apply(fetch_director)

movies["overview"] = movies["overview"].apply(lambda x: x.split())

movies["genres"] = movies["genres"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["keywords"] = movies["keywords"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["cast"] = movies["cast"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["crew"] = movies["crew"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

# ------------------------------
# Final DataFrame
# ------------------------------

new_df = movies[
    [
        "movie_id",
        "title_x",
        "tags"
    ]
].copy()

new_df["tags"] = new_df["tags"].apply(
    lambda x: " ".join(x)
)

new_df["tags"] = new_df["tags"].apply(
    lambda x: x.lower()
)

# ------------------------------
# Vectorization
# ------------------------------

cv = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = cv.fit_transform(
    new_df["tags"]
).toarray()

similarity = cosine_similarity(vectors)

# ------------------------------
# TMDB Poster
# ------------------------------

def fetch_poster(movie_id):

    api_key = "8dab9d624aae20a5893141b9d54ca55e"

    url = (
        f"https://api.themoviedb.org/3/movie/{movie_id}"
        f"?api_key={api_key}"
    )

    try:

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:
            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

    except Exception as e:
        print("Poster Error:", e)

    return "https://via.placeholder.com/300x450?text=No+Poster"

# ------------------------------
# Movie Details
# ------------------------------

def get_movie_details(movie):

    details = movies[
        movies["title_x"] == movie
    ].iloc[0]

    return {

        "title": details["title_x"],

        "poster": fetch_poster(
            details["movie_id"]
        ),

        "rating": details["vote_average"],

        "release_date": details["release_date"],

        "runtime": details["runtime"],

        "language": details[
            "original_language"
        ].upper(),

        "genres": ", ".join(
            details["genres"]
        ),

        "overview": " ".join(
            details["overview"]
        )
    }

# ------------------------------
# Recommendation Function
# ------------------------------

def recommend(movie):

    movie_index = new_df[
        new_df["title_x"] == movie
    ].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:

        movie_id = new_df.iloc[
            i[0]
        ].movie_id

        recommended_movies.append(
            new_df.iloc[i[0]].title_x
        )

        recommended_posters.append(
            fetch_poster(movie_id)
        )

    return recommended_movies, recommended_posters