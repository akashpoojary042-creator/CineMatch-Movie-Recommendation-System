
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Models"

MOVIE_DATA_PATH = MODEL_DIR / "movie_data.pkl"
SIMILARITY_PATH = MODEL_DIR / "similarity.pkl"

HF_MODEL_URL = (
    "https://huggingface.co/akashpoojary042/"
    "CineMatch-Movie-Recommendation-System/"
    "resolve/main/similarity.pkl"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 50px;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        text-align: center;
        font-size: 19px;
        color: #9CA3AF;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 29px;
        font-weight: 700;
        margin-top: 20px;
    }

    .movie-title {
        font-size: 20px;
        font-weight: 700;
        text-align: center;
        min-height: 55px;
    }

    .movie-info {
        font-size: 15px;
        text-align: center;
        color: #9CA3AF;
    }

    .similarity-text {
        font-size: 16px;
        text-align: center;
    }

    div[data-testid="stImage"] img {
        border-radius: 12px;
    }

    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 13px;
        margin-top: 40px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# MODEL DOWNLOAD FROM HUGGING FACE
# --------------------------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url, destination):
    """
    Download a large model file in chunks.
    Uses a temporary file to avoid keeping incomplete
    downloads as valid model files.
    """

    temporary_path = destination.with_suffix(".download")

    headers = {
        "User-Agent": "CineMatch-Streamlit-App"
    }

    try:
        with requests.get(
            url,
            stream=True,
            headers=headers,
            timeout=(30, 600),
            allow_redirects=True,
        ) as response:

            response.raise_for_status()

            total_size = int(
                response.headers.get("content-length", 0)
            )

            downloaded = 0

            progress = st.progress(
                0,
                text="Downloading recommendation model...",
            )

            with open(temporary_path, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

                        if total_size:
                            percentage = min(
                                int(downloaded * 100 / total_size),
                                100,
                            )

                            progress.progress(
                                percentage,
                                text=(
                                    "Downloading recommendation model: "
                                    f"{percentage}%"
                                ),
                            )

            progress.empty()

        if not temporary_path.exists():
            raise RuntimeError("Download did not create a file.")

        if temporary_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                "Downloaded file is unexpectedly small. "
                "Check the Hugging Face repository and file."
            )

        temporary_path.replace(destination)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise


@st.cache_resource(show_spinner=False)
def ensure_similarity_model():
    """
    Returns local similarity.pkl.
    Downloads from Hugging Face if it is not available.
    """

    if SIMILARITY_PATH.exists():
        return SIMILARITY_PATH

    download_file(
        HF_MODEL_URL,
        SIMILARITY_PATH,
    )

    return SIMILARITY_PATH


# --------------------------------------------------
# LOAD MOVIE DATA
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading movie database...")
def load_movie_data():

    if not MOVIE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Movie data file not found: {MOVIE_DATA_PATH}"
        )

    with open(MOVIE_DATA_PATH, "rb") as file:
        movie_data = pickle.load(file)

    if isinstance(movie_data, pd.DataFrame):
        movies = movie_data.copy()

    elif isinstance(movie_data, dict):
        movies = pd.DataFrame(movie_data)

    else:
        raise TypeError(
            "movie_data.pkl must contain a pandas DataFrame "
            "or a dictionary."
        )

    # Normalize title column
    if "title" not in movies.columns:
        if "original_title" in movies.columns:
            movies["title"] = movies["original_title"]
        else:
            raise ValueError(
                "Movie database has no title column."
            )

    movies["title"] = movies["title"].astype(str)

    # Identify TMDB ID column
    if "movie_id" not in movies.columns:

        if "id" in movies.columns:
            movies["movie_id"] = movies["id"]

        elif "tmdb_id" in movies.columns:
            movies["movie_id"] = movies["tmdb_id"]

        else:
            movies["movie_id"] = None

    movies = movies.reset_index(drop=True)

    return movies


# --------------------------------------------------
# LOAD SIMILARITY MATRIX
# --------------------------------------------------

@st.cache_resource(show_spinner="Preparing recommendations...")
def load_similarity_matrix():

    model_path = ensure_similarity_model()

    with open(model_path, "rb") as file:
        similarity = pickle.load(file)

    if not hasattr(similarity, "shape"):
        similarity = np.asarray(similarity)

    if len(similarity.shape) != 2:
        raise ValueError(
            "Similarity model must be a 2-dimensional matrix."
        )

    if similarity.shape[0] != similarity.shape[1]:
        raise ValueError(
            "Similarity matrix must be square."
        )

    return similarity


# --------------------------------------------------
# TMDB CONFIGURATION
# --------------------------------------------------

def get_tmdb_api_key():

    try:
        key = st.secrets.get("TMDB_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("TMDB_API_KEY", "")


TMDB_API_KEY = get_tmdb_api_key()


# --------------------------------------------------
# TMDB POSTER LOOKUP
# --------------------------------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(movie_title):

    if not TMDB_API_KEY:
        return None

    url = "https://api.themoviedb.org/3/search/movie"

    params = {
        "api_key": TMDB_API_KEY,
        "query": str(movie_title),
        "language": "en-US",
        "include_adult": False,
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=15,
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        if not results:
            return None

        poster_path = results[0].get("poster_path")

        if poster_path:
            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

    except requests.RequestException:
        return None

    return None


# --------------------------------------------------
# RECOMMENDATION ENGINE
# --------------------------------------------------

def get_recommendations(
    selected_movie,
    movies,
    similarity,
    number_of_recommendations=10,
    minimum_similarity=0,
):

    matching_rows = movies[
        movies["title"].str.lower()
        == selected_movie.lower()
    ]

    if matching_rows.empty:
        return []

    movie_index = int(matching_rows.index[0])

    if movie_index >= similarity.shape[0]:
        raise ValueError(
            "Movie index exceeds similarity matrix dimensions."
        )

    scores = similarity[movie_index]

    ranked_indices = np.argsort(scores)[::-1]

    recommendations = []

    for candidate_index in ranked_indices:

        candidate_index = int(candidate_index)

        # Skip selected movie itself
        if candidate_index == movie_index:
            continue

        if candidate_index >= len(movies):
            continue

        score = float(scores[candidate_index])

        if score < minimum_similarity:
            continue

        movie_row = movies.iloc[candidate_index]

        title = str(movie_row["title"])

        if title.lower() == selected_movie.lower():
            continue

        recommendations.append(
            {
                "title": title,
                "index": candidate_index,
                "score": score,
                "movie_id": movie_row.get("movie_id"),
            }
        )

        if len(recommendations) >= number_of_recommendations:
            break

    return recommendations


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Discover movies you'll love with intelligent content-based recommendations.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# LOAD REQUIRED FILES
# --------------------------------------------------

try:

    movies = load_movie_data()

    similarity = load_similarity_matrix()

    if len(movies) != similarity.shape[0]:
        st.error(
            "Movie data and similarity matrix dimensions do not match. "
            "Ensure both artifacts were generated from the same dataset."
        )
        st.stop()

except Exception as error:

    st.error("Unable to load CineMatch models.")

    st.exception(error)

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    recommendation_count = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=1,
    )

    minimum_similarity_percent = st.slider(
        "Minimum similarity (%)",
        min_value=0,
        max_value=100,
        value=0,
        step=5,
    )

    minimum_similarity = (
        minimum_similarity_percent / 100
    )

    st.divider()

    st.markdown("### About CineMatch")

    st.write(
        "CineMatch uses movie metadata and cosine similarity "
        "to discover movies with similar content."
    )

    st.caption(
        "Movie posters and search information are retrieved "
        "from TMDB."
    )


# --------------------------------------------------
# MOVIE SELECTOR
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔍 Find Similar Movies</div>',
    unsafe_allow_html=True,
)

movie_titles = sorted(
    movies["title"].dropna().unique().tolist()
)

selected_movie = st.selectbox(
    "Choose a movie you enjoy",
    options=movie_titles,
    index=None,
    placeholder="Search and select a movie...",
)


# --------------------------------------------------
# SELECTED MOVIE DISPLAY
# --------------------------------------------------

if selected_movie:

    st.divider()

    st.subheader("Your Selected Movie")

    selected_row = movies[
        movies["title"] == selected_movie
    ].iloc[0]

    selected_poster = fetch_poster(selected_movie)

    selected_col1, selected_col2 = st.columns(
        [1, 3],
        vertical_alignment="center",
    )

    with selected_col1:

        if selected_poster:
            st.image(
                selected_poster,
                width=300,
            )
        else:
            st.info("Poster unavailable")

    with selected_col2:

        st.markdown(
            f"<h2>{selected_movie}</h2>",
            unsafe_allow_html=True,
        )

        if "genres" in movies.columns:

            genres = selected_row.get("genres")

            if pd.notna(genres):
                st.write(f"🎭 Genres: {genres}")

        if "overview" in movies.columns:

            overview = selected_row.get("overview")

            if pd.notna(overview) and str(overview).strip():
                st.write(str(overview))

    # --------------------------------------------------
    # RECOMMENDATION BUTTON
    # --------------------------------------------------

    if st.button(
        "✨ Recommend Similar Movies",
        type="primary",
        use_container_width=True,
    ):

        try:

            recommendations = get_recommendations(
                selected_movie=selected_movie,
                movies=movies,
                similarity=similarity,
                number_of_recommendations=recommendation_count,
                minimum_similarity=minimum_similarity,
            )

            if not recommendations:

                st.warning(
                    "No recommendations found with the selected "
                    "similarity threshold. Try lowering it."
                )

            else:

                st.session_state["recommendations"] = recommendations
                st.session_state["selected_movie"] = selected_movie

        except Exception as error:

            st.error("Recommendation generation failed.")
            st.exception(error)


# --------------------------------------------------
# DISPLAY RECOMMENDATIONS
# --------------------------------------------------

if (
    "recommendations" in st.session_state
    and st.session_state.get("selected_movie") == selected_movie
):

    recommendations = st.session_state["recommendations"]

    st.divider()

    st.markdown(
        '<div class="section-title">🍿 Recommended For You</div>',
        unsafe_allow_html=True,
    )

    st.write(
        f"Movies similar to **{selected_movie}**"
    )

    columns = st.columns(5)

    for position, recommendation in enumerate(recommendations):

        column = columns[position % 5]

        with column:

            title = recommendation["title"]
            score = recommendation["score"]

            poster = fetch_poster(title)

            if poster:
                st.image(
                    poster,
                    width=180,
                )
            else:
                st.image(
                    "https://placehold.co/300x450?text=Poster+Unavailable",
                    width=180,
                )

            st.markdown(
                f'<div class="movie-title">{title}</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="similarity-text">'
                f'✨ Similarity: {score * 100:.1f}%'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.progress(
                min(max(score, 0.0), 1.0)
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        CineMatch | Movie Recommendation System<br>
        This product uses the TMDB API but is not endorsed
        or certified by TMDB.
    </div>
    """,
    unsafe_allow_html=True,
)
