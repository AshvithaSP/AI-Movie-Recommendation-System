import pandas as pd

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

print("Movies Shape:", movies.shape)
print("Credits Shape:", credits.shape)

print("\nMovies Columns:")
print(movies.columns.tolist())

print("\nCredits Columns:")
print(credits.columns.tolist())