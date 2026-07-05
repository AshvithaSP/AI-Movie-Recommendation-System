import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

def show_dashboard():

    movies = pd.read_csv("tmdb_5000_movies.csv")

    st.title("📊 Movie Analytics Dashboard")

    st.subheader("⭐ Top Rated Movies")

    top_movies = (
        movies[movies["vote_count"] >= 500]
        .sort_values("vote_average", ascending=False)
        .head(10)
    )

    st.dataframe(
        top_movies[
            ["title", "vote_average", "vote_count", "popularity"]
        ]
    )

    st.subheader("📈 Top 10 Most Popular Movies")

    popular = movies.sort_values(
        "popularity",
        ascending=False
    ).head(10)

    fig = plt.figure(figsize=(10,5))

    plt.bar(
        popular["title"],
        popular["popularity"]
    )

    plt.xticks(rotation=90)

    plt.ylabel("Popularity")

    st.pyplot(fig)