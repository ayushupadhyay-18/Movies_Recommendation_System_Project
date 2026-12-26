import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Load datasets
movies = pd.read_csv("dataset/movies.csv")
ratings = pd.read_csv("dataset/ratings.csv")

# Calculate average ratings
rating_data = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    total_ratings=("rating", "count")
).reset_index()

# Merge ratings with movies
movies = movies.merge(rating_data, on="movieId", how="left")

# Fill missing ratings
movies["average_rating"] = movies["average_rating"].fillna(0)
movies["total_ratings"] = movies["total_ratings"].fillna(0)

# Create ML model
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(
    movies["genres"].fillna("")
)

similarity = cosine_similarity(tfidf_matrix)

# Website
st.title("🎬 Movie Recommendation System")
st.write("Find movies similar to your favourite movie!")

movie_name = st.selectbox(
    "Select Your Favourite Movie",
    movies["title"].tolist()
)

if st.button("Recommend Movies"):

    movie_index = movies[
        movies["title"] == movie_name
    ].index[0]

    scores = list(enumerate(similarity[movie_index]))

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

            st.markdown("---")
            st.subheader("🎥 " + movie["title"])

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