import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load movie dataset
movies = pd.read_csv("dataset/movies.csv")

# Load ratings dataset
ratings = pd.read_csv("dataset/ratings.csv")

# Display first 5 movies
print(movies.head())

# Display dataset information
print("\nMovie Dataset Shape:")
print(movies.shape)

print("\nRatings Dataset Shape:")
print(ratings.shape)


# Check missing values
print("\nMissing Values:")
print(movies.isnull().sum())

# Check duplicate movies
print("\nDuplicate Movies:")
print(movies.duplicated().sum())

# Count movie genres
print("\nTop 10 Movie Genres:")
genres = movies['genres'].str.split('|').explode()
print(genres.value_counts().head(10))


# Create TF-IDF model
tfidf = TfidfVectorizer()

# Convert movie genres into numbers
tfidf_matrix = tfidf.fit_transform(movies['genres'])

# Calculate movie similarity
similarity = cosine_similarity(tfidf_matrix)

# Create recommendation function
def recommend_movies(movie_name):

    movie_list = movies[
        movies['title'].str.contains(
            movie_name, case=False, na=False, regex=False
        )
    ]

    if movie_list.empty:
        print("Movie not found!")
        return

    movie_index = movie_list.index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(
        scores, key=lambda x: x[1], reverse=True
    )

    print("\nRecommended Movies:")

    for index, score in scores[1:6]:
        print(movies.iloc[index]['title'])


# Test recommendation system
recommend_movies("Toy Story")
