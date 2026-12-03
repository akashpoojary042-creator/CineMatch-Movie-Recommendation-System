
import streamlit as st
import pandas as pd
import joblib
import requests
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CineMatch - Movie Recommendations",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #ffffff;
}

.main-title {
    font-size: 50px;
    font-weight: 800;
    text-align: center;
    color: #ff4b4b;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 19px;
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 35px;
}

.section-title {
    font-size: 29px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
}

.movie-title {
    font-size: 20px;
    font-weight: 700;
    min-height: 48px;
    margin-top: 10px;
    color: #ffffff;
}

.movie-info {
    font-size: 15px;
    color: #cccccc;
    margin-top: 5px;
}

.similarity {
    font-size: 16px;
    font-weight: bold;
    color: #00d4aa;
    margin-top: 8px;
}

div.stButton > button {
    background-color: #ff4b4b;
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 17px;
    font-weight: bold;
    padding: 10px 25px;
}

div.stButton > button:hover {
    background-color: #e63939;
    color: white;
}

[data-testid="stMetricValue"] {
    font-size: 25px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PATHS AND API KEY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Correct capitalization for Streamlit Cloud / Linux
MODEL_DIR = BASE_DIR / "Models"

MOVIE_DATA_PATH = MODEL_DIR / "movie_data.pkl"
SIMILARITY_PATH = MODEL_DIR / "similarity.pkl"

try:
    API_KEY = st.secrets["TMDB_API_KEY"].strip()
except Exception:
    API_KEY = ""

# --------------------------------------------------
# LOAD MODEL DATA
# --------------------------------------------------

@st.cache_resource
def load_movie_data(path):
    return pd.read_pickle(path)


@st.cache_resource
def load_similarity(path):
    return joblib.load(path)


if not MOVIE_DATA_PATH.exists():
    st.error(
        f"Movie data file not found: {MOVIE_DATA_PATH}. "
        "Check that Models/movie_data.pkl is committed to GitHub."
    )
    st.stop()

if not SIMILARITY_PATH.exists():
    st.error(
        "The similarity model is missing. "
        "Models/similarity.pkl is approximately 184 MB and was excluded "
        "from GitHub. Upload it to external model storage and configure "
        "the app to download it securely, or use Git LFS."
    )
    st.stop()

try:
    movies = load_movie_data(MOVIE_DATA_PATH)
    similarity = load_similarity(SIMILARITY_PATH)

except Exception as e:
    st.error(f"Error loading movie model: {e}")
    st.stop()

# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

required_columns = [
    "original_title",
    "release_date",
    "vote_average",
    "popularity",
    "runtime",
    "genres_list"
]

for column in required_columns:
    if column not in movies.columns:
        st.error(f"Missing required column: {column}")
        st.stop()

if len(movies) != len(similarity):
    st.error(
        "Movie data and similarity matrix dimensions do not match."
    )
    st.stop()

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def safe_number(value, default=0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def get_year(date):
    try:
        return str(pd.to_datetime(date).year)
    except Exception:
        return "N/A"


def get_genres(genres):
    if isinstance(genres, list):
        return ", ".join(str(g) for g in genres)
    return "N/A"


# --------------------------------------------------
# TMDB POSTER FUNCTION
# --------------------------------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def get_movie_poster(movie_title, movie_year, api_key):

    if not api_key:
        return None

    try:
        params = {
            "api_key": api_key,
            "query": str(movie_title),
            "include_adult": "false"
        }

        if movie_year != "N/A":
            params["year"] = movie_year

        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=15
        )

        if response.status_code != 200:
            return None

        results = response.json().get("results", [])

        if not results:
            return None

        selected = results[0]

        if movie_year != "N/A":
            for result in results:
                release_date = result.get("release_date", "")
                if release_date.startswith(movie_year):
                    selected = result
                    break

        poster_path = selected.get("poster_path")

        if poster_path:
            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

        return None

    except requests.RequestException:
        return None

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover movies similar to your favourites'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Settings")

number_of_recommendations = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)

minimum_similarity = st.sidebar.slider(
    "Minimum similarity (%)",
    min_value=0,
    max_value=100,
    value=15
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎬 About CineMatch")

st.sidebar.write(
    "CineMatch is a content-based movie recommendation "
    "system built using Python, Machine Learning and Streamlit."
)

st.sidebar.write(
    "It recommends movies based on similarities between "
    "movie content and features."
)

# --------------------------------------------------
# MOVIE SELECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔍 Select a Movie</div>',
    unsafe_allow_html=True
)

movie_list = movies["original_title"].astype(str).tolist()

selected_movie = st.selectbox(
    "Choose your favourite movie",
    movie_list
)

movie_index = movies.index[
    movies["original_title"].astype(str) == selected_movie
][0]

selected_data = movies.loc[movie_index]

# --------------------------------------------------
# SELECTED MOVIE DETAILS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🎥 Selected Movie</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([1, 2])

with col1:
    year = get_year(selected_data["release_date"])

    poster = get_movie_poster(
        selected_movie,
        year,
        API_KEY
    )

    if poster:
        st.image(poster, width=300)
    else:
        st.info("Poster not available")

with col2:
    st.markdown(f"## {selected_movie}")
    st.write(f"📅 **Release Year:** {year}")
    st.write(
        f"⭐ **Rating:** "
        f"{safe_number(selected_data['vote_average']):.1f}/10"
    )
    st.write(
        f"🎭 **Genres:** "
        f"{get_genres(selected_data['genres_list'])}"
    )
    st.write(
        f"⏱️ **Runtime:** "
        f"{safe_number(selected_data['runtime']):.0f} minutes"
    )
    st.write(
        f"📈 **Popularity:** "
        f"{safe_number(selected_data['popularity']):.1f}"
    )

# --------------------------------------------------
# RECOMMENDATION BUTTON
# --------------------------------------------------

st.markdown("---")

if st.button(
    "✨ Recommend Similar Movies",
    use_container_width=True
):

    with st.spinner("Finding movies you may like..."):

        scores = list(enumerate(similarity[movie_index]))

        scores = sorted(
            scores,
            key=lambda x: x[1],
            reverse=True
        )

        scores = [
            item for item in scores
            if item[0] != movie_index
            and item[1] * 100 >= minimum_similarity
        ]

        scores = scores[:number_of_recommendations]

        st.session_state["recommendations"] = scores
        st.session_state["selected_movie"] = selected_movie

# --------------------------------------------------
# DISPLAY RECOMMENDATIONS
# --------------------------------------------------

if (
    "recommendations" in st.session_state
    and st.session_state.get("selected_movie") == selected_movie
):

    recommendations = st.session_state["recommendations"]

    st.markdown("---")
    st.markdown(
        '<div class="section-title">🍿 Recommended Movies</div>',
        unsafe_allow_html=True
    )

    if not recommendations:
        st.warning(
            "No movies found. Try reducing the minimum similarity."
        )

    else:
        for start in range(0, len(recommendations), 4):

            batch = recommendations[start:start + 4]
            columns = st.columns(4)

            for col, (index, score) in zip(columns, batch):

                movie = movies.iloc[index]

                title = str(movie["original_title"])
                movie_year = get_year(movie["release_date"])

                with col:

                    poster = get_movie_poster(
                        title,
                        movie_year,
                        API_KEY
                    )

                    if poster:
                        st.image(poster, width=180)
                    else:
                        st.info("Poster unavailable")

                    st.markdown(
                        f'<div class="movie-title">{title}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="movie-info">📅 {movie_year}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="movie-info">'
                        f'⭐ {safe_number(movie["vote_average"]):.1f}/10'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="movie-info">'
                        f'🎭 {get_genres(movie["genres_list"])}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    percentage = score * 100

                    st.markdown(
                        f'<div class="similarity">'
                        f'🎯 Similarity: {percentage:.1f}%'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.progress(
                        min(max(float(score), 0.0), 1.0)
                    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#999999; font-size:14px;">
        🎬 CineMatch | Movie Recommendation System
        <br><br>
        Movie data and images are provided by TMDB.
        <br>
        This product uses the TMDB API but is not endorsed
        or certified by TMDB.
    </div>
    """,
    unsafe_allow_html=True
)
