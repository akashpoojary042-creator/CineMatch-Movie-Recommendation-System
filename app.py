
import os
import json
import ast
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        text-align:center;
        font-size:50px;
        font-weight:800;
        margin-bottom:0;
    }

    .subtitle {
        text-align:center;
        font-size:19px;
        color:#9CA3AF;
        margin-bottom:30px;
    }

    .section-title {
        font-size:29px;
        font-weight:700;
        margin-top:20px;
    }

    .movie-title {
        font-size:20px;
        font-weight:700;
        text-align:center;
        min-height:55px;
    }

    .similarity-text {
        font-size:16px;
        text-align:center;
        margin-top:8px;
    }

    .footer {
        text-align:center;
        color:#9CA3AF;
        font-size:13px;
        margin-top:40px;
    }

    div[data-testid="stImage"] img {
        border-radius:12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# TMDB API CONFIG
# =========================================================

def get_tmdb_api_key():

    try:
        value = st.secrets.get("TMDB_API_KEY", "")
        if value:
            return str(value).strip()
    except Exception:
        pass

    return os.getenv("TMDB_API_KEY", "").strip()


def get_tmdb_bearer_token():

    try:
        value = st.secrets.get("TMDB_ACCESS_TOKEN", "")
        if value:
            return str(value).strip()
    except Exception:
        pass

    return os.getenv("TMDB_ACCESS_TOKEN", "").strip()


# =========================================================
# HUGGING FACE MODEL DOWNLOAD
# =========================================================

def download_similarity_model():

    if SIMILARITY_PATH.exists():

        if SIMILARITY_PATH.stat().st_size > 100_000_000:
            return SIMILARITY_PATH

        SIMILARITY_PATH.unlink()

    temporary_path = MODEL_DIR / "similarity.pkl.download"

    try:

        with requests.get(
            HF_MODEL_URL,
            stream=True,
            allow_redirects=True,
            timeout=(30, 600),
            headers={"User-Agent": "CineMatch-Streamlit"},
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
                                100,
                                int(downloaded * 100 / total_size),
                            )

                            progress.progress(
                                percentage,
                                text=f"Downloading model: {percentage}%",
                            )

            progress.empty()

        if temporary_path.stat().st_size < 100_000_000:
            raise RuntimeError(
                "Downloaded similarity model is unexpectedly small."
            )

        test_model = joblib.load(temporary_path)

        if not isinstance(test_model, np.ndarray):
            test_model = np.asarray(test_model)

        if test_model.shape != (4803, 4803):
            raise ValueError(
                f"Unexpected similarity matrix shape: {test_model.shape}"
            )

        del test_model

        temporary_path.replace(SIMILARITY_PATH)

        return SIMILARITY_PATH

    except Exception as error:

        if temporary_path.exists():
            temporary_path.unlink()

        raise RuntimeError(
            f"Hugging Face model error: {error}"
        ) from error


# =========================================================
# MOVIE DATA
# =========================================================

@st.cache_resource(show_spinner="Loading movie database...")
def load_movie_data():

    if not MOVIE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Movie data missing: {MOVIE_DATA_PATH}"
        )

    with open(MOVIE_DATA_PATH, "rb") as file:
        data = pickle.load(file)

    if isinstance(data, pd.DataFrame):
        movies = data.copy()

    elif isinstance(data, dict):
        movies = pd.DataFrame(data)

    else:
        raise TypeError(
            "movie_data.pkl must contain DataFrame or dictionary."
        )

    if "title" not in movies.columns:

        if "original_title" in movies.columns:
            movies["title"] = movies["original_title"]

        else:
            raise ValueError("Movie title column is missing.")

    movies["title"] = movies["title"].astype(str)

    return movies.reset_index(drop=True)


# =========================================================
# SIMILARITY MATRIX
# =========================================================

@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_similarity_matrix():

    model_path = download_similarity_model()

    similarity = joblib.load(model_path)

    if not isinstance(similarity, np.ndarray):
        similarity = np.asarray(similarity)

    if similarity.shape != (4803, 4803):
        raise ValueError(
            f"Invalid similarity matrix shape: {similarity.shape}"
        )

    return similarity


# =========================================================
# GENRE FORMATTER
# =========================================================

def format_genres(value):

    if value is None:
        return "Not available"

    if isinstance(value, float) and pd.isna(value):
        return "Not available"

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return "Not available"

        try:
            value = json.loads(value)
        except Exception:
            try:
                value = ast.literal_eval(value)
            except Exception:
                return value

    if isinstance(value, list):

        names = []

        for item in value:

            if isinstance(item, dict):
                name = item.get("name")
                if name:
                    names.append(str(name))

            elif isinstance(item, str):
                names.append(item)

        if names:
            return " • ".join(names)

    return str(value)


# =========================================================
# TMDB POSTER LOOKUP WITH DIAGNOSTICS
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_poster(movie_title):

    api_key = get_tmdb_api_key()
    bearer_token = get_tmdb_bearer_token()

    if not api_key and not bearer_token:
        return None, "TMDB credentials missing in Streamlit Secrets"

    headers = {}

    params = {
        "query": str(movie_title),
        "language": "en-US",
        "include_adult": "false",
    }

    # TMDB v4 Bearer token, if configured
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    # TMDB v3 API key, if configured
    elif api_key:
        params["api_key"] = api_key

    try:

        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            headers=headers,
            params=params,
            timeout=20,
        )

        if response.status_code != 200:

            try:
                detail = response.json().get(
                    "status_message",
                    "TMDB request failed",
                )
            except Exception:
                detail = response.text[:180]

            return None, f"TMDB HTTP {response.status_code}: {detail}"

        data = response.json()
        results = data.get("results", [])

        if not results:
            return None, "TMDB search returned no results"

        # Find a result that has an actual poster
        result = next(
            (
                movie for movie in results
                if movie.get("poster_path")
            ),
            None,
        )

        if not result:
            return None, "TMDB found movie but no poster_path"

        poster_path = result["poster_path"]

        poster_url = (
            "https://image.tmdb.org/t/p/w500"
            + poster_path
        )

        return poster_url, "OK"

    except requests.Timeout:
        return None, "TMDB request timed out"

    except requests.RequestException as error:
        return None, f"TMDB network error: {type(error).__name__}"

    except Exception as error:
        return None, f"Poster error: {type(error).__name__}"


# =========================================================
# RECOMMENDATION ENGINE
# =========================================================

def get_recommendations(
    selected_movie,
    movies,
    similarity,
    number_of_recommendations,
    minimum_similarity,
):

    matching_rows = movies[
        movies["title"].str.lower()
        == selected_movie.lower()
    ]

    if matching_rows.empty:
        return []

    movie_index = int(matching_rows.index[0])

    scores = similarity[movie_index]

    ranked_indices = np.argsort(scores)[::-1]

    recommendations = []

    for candidate_index in ranked_indices:

        candidate_index = int(candidate_index)

        if candidate_index == movie_index:
            continue

        if candidate_index >= len(movies):
            continue

        score = float(scores[candidate_index])

        if score < minimum_similarity:
            continue

        title = str(
            movies.iloc[candidate_index]["title"]
        )

        if title.lower() == selected_movie.lower():
            continue

        recommendations.append(
            {
                "title": title,
                "score": score,
                "index": candidate_index,
            }
        )

        if len(recommendations) >= number_of_recommendations:
            break

    return recommendations


# =========================================================
# HEADER
# =========================================================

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


# =========================================================
# LOAD DATA
# =========================================================

try:

    movies = load_movie_data()
    similarity = load_similarity_matrix()

    if len(movies) != similarity.shape[0]:
        st.error(
            "Movie database and similarity matrix do not align."
        )
        st.stop()

except Exception as error:

    st.error("Unable to load CineMatch models.")
    st.exception(error)
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("⚙️ Settings")

    recommendation_count = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
    )

    similarity_percent = st.slider(
        "Minimum similarity (%)",
        min_value=0,
        max_value=100,
        value=0,
        step=5,
    )

    minimum_similarity = similarity_percent / 100

    st.divider()

    st.markdown("### About CineMatch")

    st.write(
        "CineMatch uses movie metadata and cosine similarity "
        "to recommend movies with similar content."
    )

    st.caption(
        "Movie posters and search information are retrieved from TMDB."
    )


# =========================================================
# MOVIE SELECTOR
# =========================================================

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


# =========================================================
# SELECTED MOVIE DISPLAY
# =========================================================

if selected_movie:

    st.divider()
    st.subheader("Your Selected Movie")

    selected_row = movies[
        movies["title"] == selected_movie
    ].iloc[0]

    selected_poster, selected_poster_status = fetch_poster(
        selected_movie
    )

    left, right = st.columns(
        [1, 3],
        vertical_alignment="center",
    )

    with left:

        if selected_poster:
            st.image(selected_poster, width=300)
        else:
            st.info("Poster unavailable")
            st.caption(selected_poster_status)

    with right:

        st.markdown(
            f"<h2>{selected_movie}</h2>",
            unsafe_allow_html=True,
        )

        if "genres" in movies.columns:
            st.write(
                "🎭 Genres:",
                format_genres(selected_row.get("genres")),
            )

        if "overview" in movies.columns:

            overview = selected_row.get("overview")

            if (
                overview is not None
                and not pd.isna(overview)
                and str(overview).strip()
            ):
                st.write(str(overview))

    if st.button(
        "✨ Recommend Similar Movies",
        type="primary",
        use_container_width=True,
    ):

        recommendations = get_recommendations(
            selected_movie,
            movies,
            similarity,
            recommendation_count,
            minimum_similarity,
        )

        st.session_state["recommendations"] = recommendations
        st.session_state["selected_movie"] = selected_movie


# =========================================================
# RECOMMENDATIONS
# =========================================================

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

    st.write(f"Movies similar to **{selected_movie}**")

    if not recommendations:

        st.warning(
            "No recommendations found. Lower the minimum similarity."
        )

    else:

        columns = st.columns(5)

        for position, recommendation in enumerate(recommendations):

            title = recommendation["title"]
            score = recommendation["score"]

            column = columns[position % 5]

            with column:

                poster, poster_status = fetch_poster(title)

                if poster:

                    st.image(poster, width=180)

                else:

                    st.markdown(
                        """
                        <div style="
                            width:180px;
                            height:270px;
                            border-radius:12px;
                            background:#202020;
                            display:flex;
                            align-items:center;
                            justify-content:center;
                            text-align:center;
                            padding:12px;
                        ">
                            Poster unavailable
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Diagnostic shown below failed posters
                    with st.expander("Poster issue"):
                        st.caption(poster_status)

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


# =========================================================
# FOOTER
# =========================================================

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
