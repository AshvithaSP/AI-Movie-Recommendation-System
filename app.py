import streamlit as st
from recommendation import recommend, new_df, get_movie_details
from dashboard import show_dashboard

st.set_page_config(
    page_title="AI Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🎬 Recommendation",
        "📊 Dashboard",
        "ℹ️ About"
    ]
)

if page == "🎬 Recommendation":

    st.title("🎬 AI Movie Recommendation System")

    movie = st.selectbox(
        "Choose a Movie",
        new_df["title_x"].values
    )

    # Display movie details
    details = get_movie_details(movie)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(details["poster"], width=250)

    with col2:
        st.subheader(details["title"])
        st.write(f"⭐ **Rating:** {details['rating']}")
        st.write(f"📅 **Release Date:** {details['release_date']}")
        st.write(f"⏱ **Runtime:** {details['runtime']} minutes")
        st.write(f"🌍 **Language:** {details['language']}")
        st.write(f"🎭 **Genres:** {details['genres']}")
        st.write("### 📝 Overview")
        st.write(details["overview"])

    if st.button("Recommend"):

        names, posters = recommend(movie)

        st.subheader("Recommended Movies")

        cols = st.columns(5)

        for i in range(5):
            with cols[i]:
                st.image(posters[i], use_container_width=True)
                st.caption(names[i])

elif page == "📊 Dashboard":

    show_dashboard()

else:

    st.title("ℹ️ About Project")

    st.write("""
This project recommends similar movies using AI.

### Technologies Used

- Python
- Pandas
- Scikit-Learn
- Streamlit
- Matplotlib
- TMDB API

### Machine Learning

- CountVectorizer
- Cosine Similarity

### Dataset

TMDB 5000 Movies Dataset
""")