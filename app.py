import streamlit as st
import pandas as pd
import requests
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# TMDB API Key
API_KEY = st.secrets.get("TMDB_API_KEY", "")

# Load datasets with caching
@st.cache_data
def load_data():
    movies = pd.read_csv("dataset/movies.csv")
    ratings = pd.read_csv("dataset/ratings.csv")

    return movies, ratings

movies, ratings = load_data()

# Calculate average ratings
rating_data = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    total_ratings=("rating", "count")
).reset_index()

# Merge ratings with movies
movies = movies.merge(rating_data, on="movieId", how="left")

movies["average_rating"] = movies["average_rating"].fillna(0)
movies["total_ratings"] = movies["total_ratings"].fillna(0)

# Create ML model with caching
@st.cache_data
def create_similarity(genres):

    tfidf = TfidfVectorizer()

    tfidf_matrix = tfidf.fit_transform(genres)

    similarity = cosine_similarity(tfidf_matrix)

    return similarity

genres = tuple(movies["genres"].fillna("").astype(str))

similarity = create_similarity(genres)

# Fetch movie poster from TMDB

@st.cache_data(ttl=86400)
def get_movie_poster(title):

    if not API_KEY:
        return None

    year_match = re.search(r"\((\d{4})\)\s*$", title)
    year = year_match.group(1) if year_match else None

    clean_title = re.sub(
        r"\s*\(\d{4}\)\s*$", "", title
    ).strip()

    # Correct old MovieLens title format
    for article in ["The", "A", "An"]:
        suffix = ", " + article

        if clean_title.endswith(suffix):
            clean_title = (
                article + " " +
                clean_title[:-len(suffix)]
            )
            break

    search_url = "https://api.themoviedb.org/3/search/movie"

    queries = [clean_title]

    # Try without year if first search fails
    for query in queries:
        try:
            params = {
                "api_key": API_KEY,
                "query": query,
                "include_adult": False
            }

            if year:
                params["year"] = year

            response = requests.get(
                search_url,
                params=params,
                timeout=10
            )
            response.raise_for_status()

            results = response.json().get("results", [])

            # Retry without year
            if not any(x.get("poster_path") for x in results):
                params.pop("year", None)

                response = requests.get(
                    search_url,
                    params=params,
                    timeout=10
                )
                response.raise_for_status()
                results = response.json().get("results", [])

            # Prefer matching release year
            if year:
                results.sort(
                    key=lambda x: (
                        not str(x.get("release_date", "")).startswith(year)
                    )
                )

            for movie in results:
                if movie.get("poster_path"):
                    return (
                        "https://image.tmdb.org/t/p/w500"
                        + movie["poster_path"]
                    )

        except requests.RequestException:
            continue

    return None



# Website
st.title("🎬 Movie Recommendation System")

st.write(
    "Find movies similar to your favourite movie!"
)

movie_name = st.selectbox(
    "Select Your Favourite Movie",
    movies["title"].tolist()
)

if st.button("Recommend Movies"):

    movie_index = movies[
        movies["title"] == movie_name
    ].index[0]

    scores = list(
        enumerate(similarity[movie_index])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    st.subheader("🍿 Recommended Movies")

    count = 0

    for index, score in scores:

        if index != movie_index:

            movie = movies.iloc[index]

            poster_url = get_movie_poster(
                movie["title"]
            )

            st.markdown("---")

            col1, col2 = st.columns([1, 3])

            with col1:

                if poster_url:
                    st.image(
                        poster_url,
                        use_container_width=True
                    )
                else:
                    st.info("Poster not available")

            with col2:

                st.subheader(
                    "🎥 " + movie["title"]
                )

                st.write(
                    "⭐ Average Rating:",
                    round(movie["average_rating"], 2),
                    "/ 5"
                )

                st.write(
                    "👥 Total Ratings:",
                    int(movie["total_ratings"])
                )

            count += 1

        if count == 5:
            break

st.caption(
    "Movie data and posters provided by TMDB."
)
