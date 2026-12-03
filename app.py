
import os
import json
import ast
import pickle
from pathlib import Path

import requests
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendations",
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

MODEL_DIR.mkdir(exist_ok=True)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1600px;
    }

    h1 {
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        color: #9ca3af;
        font-size: 17px;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    .section-heading {
        font-size: 27px;
        font-weight: 750;
        margin-top: 12px;
        margin-bottom: 18px;
    }

    .movie-card-title {
        font-size: 17px;
        font-weight: 700;
        min-height: 48px;
        line-height: 1.35;
        margin-top: 10px;
        margin-bottom: 8px;
    }

    .movie-meta {
        font-size: 13px;
        color: #c0c0c0;
        line-height: 1.9;
    }

    .selected-title {
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 15px;
    }

    .selected-meta {
        font-size: 15px;
        line-height: 2.1;
        color: #d2d2d2;
    }

    .similarity-label {
        font-size: 14px;
        font-weight: 700;
        margin-top: 9px;
        margin-bottom: 5px;
    }

    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 13px;
        margin-top: 45px;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
    }

    div[data-testid="stProgressBar"] {
        height: 8px;
    }

    button[kind="primary"] {
        min-height: 48px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TMDB CREDENTIALS
# ============================================================

def get_tmdb_credentials():

    api_key = ""
    bearer = ""

    try:
        api_key = str(
            st.secrets.get("TMDB_API_KEY", "")
        ).strip()

        bearer = str(
            st.secrets.get("TMDB_ACCESS_TOKEN", "")
        ).strip()

    except Exception:
        pass

    api_key = api_key or os.getenv("TMDB_API_KEY", "")
    bearer = bearer or os.getenv("TMDB_ACCESS_TOKEN", "")

    return api_key.strip(), bearer.strip()


def tmdb_request(url, params=None):

    api_key, bearer = get_tmdb_credentials()

    headers = {}
    params = params.copy() if params else {}

    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    elif api_key:
        params["api_key"] = api_key

    else:
        return None

    try:

        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=15,
        )

        if response.status_code != 200:
            return None

        return response.json()

    except requests.RequestException:
        return None


# ============================================================
# HUGGING FACE SIMILARITY MATRIX
# ============================================================

def download_similarity_model():

    if SIMILARITY_PATH.exists():

        if SIMILARITY_PATH.stat().st_size > 100_000_000:
            return SIMILARITY_PATH

        SIMILARITY_PATH.unlink()

    temp_path = MODEL_DIR / "similarity.download"

    try:

        with requests.get(
            HF_MODEL_URL,
            stream=True,
            timeout=(30, 600),
        ) as response:

            response.raise_for_status()

            with open(temp_path, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:
                        file.write(chunk)

        if temp_path.stat().st_size < 100_000_000:
            raise ValueError("Downloaded model file is too small.")

        test_model = joblib.load(temp_path)

        if not isinstance(test_model, np.ndarray):
            test_model = np.asarray(test_model)

        if test_model.shape != (4803, 4803):
            raise ValueError(
                f"Invalid similarity matrix: {test_model.shape}"
            )

        del test_model

        temp_path.replace(SIMILARITY_PATH)

        return SIMILARITY_PATH

    except Exception:

        if temp_path.exists():
            temp_path.unlink()

        raise


# ============================================================
# LOAD MOVIES
# ============================================================

@st.cache_resource(show_spinner="Loading CineMatch database...")
def load_movies():

    if not MOVIE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Movie database not found: {MOVIE_DATA_PATH}"
        )

    with open(MOVIE_DATA_PATH, "rb") as file:
        data = pickle.load(file)

    if isinstance(data, pd.DataFrame):
        movies = data.copy()

    elif isinstance(data, dict):
        movies = pd.DataFrame(data)

    else:
        raise TypeError(
            "movie_data.pkl must contain DataFrame or dictionary"
        )

    if "title" not in movies.columns:

        if "original_title" in movies.columns:
            movies["title"] = movies["original_title"]

        else:
            raise ValueError("Movie title column not found.")

    movies["title"] = movies["title"].astype(str)

    return movies.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading recommendation model...")
def load_similarity():

    path = download_similarity_model()

    matrix = joblib.load(path)

    if not isinstance(matrix, np.ndarray):
        matrix = np.asarray(matrix)

    if matrix.shape != (4803, 4803):
        raise ValueError(
            f"Expected similarity shape (4803, 4803), got {matrix.shape}"
        )

    return matrix


# ============================================================
# FORMAT GENRES
# ============================================================

def format_genres(value):

    if value is None:
        return "Not available"

    if isinstance(value, float) and pd.isna(value):
        return "Not available"

    if isinstance(value, str):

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
            return ", ".join(names)

    return str(value)


# ============================================================
# TMDB SEARCH AND MOVIE METADATA
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_tmdb_movie(title):

    data = tmdb_request(
        "https://api.themoviedb.org/3/search/movie",
        {
            "query": title,
            "language": "en-US",
            "include_adult": "false",
        },
    )

    if not data:
        return {}

    results = data.get("results", [])

    if not results:
        return {}

    # Prefer exact title match
    title_lower = title.lower().strip()

    exact = next(
        (
            item for item in results
            if item.get("title", "").lower().strip()
            == title_lower
        ),
        None,
    )

    chosen = exact or results[0]

    return chosen


@st.cache_data(ttl=86400, show_spinner=False)
def get_tmdb_details(movie_id):

    if not movie_id:
        return {}

    data = tmdb_request(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        {"language": "en-US"},
    )

    return data or {}


def get_poster_url(title):

    result = get_tmdb_movie(title)

    poster_path = result.get("poster_path")

    if not poster_path:
        return None

    return (
        "https://image.tmdb.org/t/p/w500"
        + poster_path
    )


def movie_metadata(title, row=None):

    result = get_tmdb_movie(title)

    movie_id = result.get("id")
    details = get_tmdb_details(movie_id) if movie_id else {}

    year = ""

    release_date = (
        details.get("release_date")
        or result.get("release_date")
        or ""
    )

    if release_date:
        year = str(release_date)[:4]

    rating = (
        details.get("vote_average")
        or result.get("vote_average")
    )

    popularity = (
        details.get("popularity")
        or result.get("popularity")
    )

    runtime = details.get("runtime")

    if row is not None:

        if not year:
            local_date = row.get("release_date")

            if local_date and not pd.isna(local_date):
                year = str(local_date)[:4]

        if rating is None:
            rating = row.get("vote_average")

        if popularity is None:
            popularity = row.get("popularity")

        if runtime is None:
            runtime = row.get("runtime")

    return {
        "year": year or "N/A",
        "rating": rating,
        "runtime": runtime,
        "popularity": popularity,
        "genres": details.get("genres"),
        "poster": (
            "https://image.tmdb.org/t/p/w500"
            + result["poster_path"]
            if result.get("poster_path")
            else None
        ),
        "overview": details.get("overview")
        or result.get("overview")
        or "",
    }


# ============================================================
# RECOMMENDATIONS
# ============================================================

def recommend_movies(
    title,
    movies,
    similarity,
    count,
    minimum_similarity,
):

    matches = movies[
        movies["title"].str.lower() == title.lower()
    ]

    if matches.empty:
        return []

    movie_index = int(matches.index[0])

    scores = similarity[movie_index]

    indices = np.argsort(scores)[::-1]

    recommendations = []

    for idx in indices:

        idx = int(idx)

        if idx == movie_index:
            continue

        if idx >= len(movies):
            continue

        score = float(scores[idx])

        if score < minimum_similarity:
            continue

        row = movies.iloc[idx]

        recommendations.append(
            {
                "title": str(row["title"]),
                "score": score,
                "index": idx,
                "row": row,
            }
        )

        if len(recommendations) >= count:
            break

    return recommendations


# ============================================================
# DISPLAY MOVIE METADATA
# ============================================================

def display_metadata(meta, genres=None):

    year = meta.get("year", "N/A")
    rating = meta.get("rating")
    runtime = meta.get("runtime")
    popularity = meta.get("popularity")

    st.markdown(
        f"🗓️ **Release Year:** {year}"
    )

    if rating is not None and not pd.isna(rating):

        try:
            st.markdown(
                f"⭐ **Rating:** {float(rating):.1f}/10"
            )
        except Exception:
            pass

    if genres:
        st.markdown(f"🎭 **Genres:** {genres}")

    if runtime is not None and not pd.isna(runtime):

        try:
            st.markdown(
                f"⏱️ **Runtime:** {int(runtime)} minutes"
            )
        except Exception:
            pass

    if popularity is not None and not pd.isna(popularity):

        try:
            st.markdown(
                f"📊 **Popularity:** {float(popularity):.1f}"
            )
        except Exception:
            pass


# ============================================================
# HEADER
# ============================================================

st.title("🎬 CineMatch")

st.markdown(
    """
    <div class="hero-subtitle">
    Discover your next favorite movie with intelligent recommendations.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD DATA
# ============================================================

try:

    movies = load_movies()
    similarity = load_similarity()

    if len(movies) != similarity.shape[0]:
        st.error(
            "Movie database and similarity matrix sizes do not match."
        )
        st.stop()

except Exception as error:

    st.error("Unable to load CineMatch models.")
    st.exception(error)
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    recommendation_count = st.slider(
        "Number of recommendations",
        min_value=4,
        max_value=20,
        value=12,
    )

    similarity_percent = st.slider(
        "Minimum similarity (%)",
        min_value=0,
        max_value=100,
        value=0,
        step=5,
    )

    st.divider()

    st.markdown("### About CineMatch")

    st.write(
        "CineMatch is a content-based movie recommendation system "
        "built using Python, machine learning and Streamlit."
    )

    st.write(
        "It recommends movies based on similarity between "
        "movie content and metadata."
    )

    st.caption(
        "Movie posters and additional metadata are retrieved from TMDB."
    )


# ============================================================
# SELECT MOVIE
# ============================================================

st.markdown(
    '<div class="section-heading">🔍 Find Similar Movies</div>',
    unsafe_allow_html=True,
)

titles = sorted(
    movies["title"].dropna().unique().tolist()
)

selected_movie = st.selectbox(
    "Choose a movie you enjoy",
    titles,
    index=None,
    placeholder="Search for a movie...",
)


# ============================================================
# SELECTED MOVIE DISPLAY
# ============================================================

if selected_movie:

    selected_row = movies[
        movies["title"] == selected_movie
    ].iloc[0]

    selected_meta = movie_metadata(
        selected_movie,
        selected_row,
    )

    st.divider()

    st.markdown(
        '<div class="section-heading">🎞️ Selected Movie</div>',
        unsafe_allow_html=True,
    )

    poster_col, detail_col = st.columns(
        [1, 3],
        vertical_alignment="center",
    )

    with poster_col:

        if selected_meta["poster"]:

            st.image(
                selected_meta["poster"],
                width=300,
            )

        else:

            st.info("Poster unavailable")

    with detail_col:

        st.markdown(
            f'<div class="selected-title">{selected_movie}</div>',
            unsafe_allow_html=True,
        )

        local_genres = format_genres(
            selected_row.get("genres")
        )

        tmdb_genres = selected_meta.get("genres")

        if isinstance(tmdb_genres, list):

            names = [
                genre.get("name")
                for genre in tmdb_genres
                if genre.get("name")
            ]

            if names:
                local_genres = ", ".join(names)

        display_metadata(
            selected_meta,
            genres=local_genres,
        )

        overview = (
            selected_meta.get("overview")
            or selected_row.get("overview")
            or ""
        )

        if overview and not pd.isna(overview):
            st.write(overview)

    st.divider()

    if st.button(
        "✨ Recommend Similar Movies",
        type="primary",
        use_container_width=True,
    ):

        results = recommend_movies(
            selected_movie,
            movies,
            similarity,
            recommendation_count,
            similarity_percent / 100,
        )

        st.session_state["cine_results"] = results
        st.session_state["cine_selected"] = selected_movie


# ============================================================
# RECOMMENDATION CARDS — FOUR PER ROW
# ============================================================

if (
    selected_movie
    and st.session_state.get("cine_selected") == selected_movie
    and "cine_results" in st.session_state
):

    results = st.session_state["cine_results"]

    st.divider()

    st.markdown(
        '<div class="section-heading">🍿 Recommended Movies</div>',
        unsafe_allow_html=True,
    )

    st.caption(f"Movies similar to {selected_movie}")

    if not results:

        st.warning(
            "No recommendations found. Lower the similarity threshold."
        )

    else:

        # Four cards per row, like the reference design
        for start in range(0, len(results), 4):

            row_results = results[start:start + 4]
            columns = st.columns(4, gap="large")

            for col, item in zip(columns, row_results):

                with col:

                    title = item["title"]
                    score = item["score"]
                    local_row = item["row"]

                    meta = movie_metadata(
                        title,
                        local_row,
                    )

                    poster = meta.get("poster")

                    if poster:

                        st.image(
                            poster,
                            use_container_width=True,
                        )

                    else:

                        st.markdown(
                            """
                            <div style="
                                width:100%;
                                height:250px;
                                background:#202124;
                                border-radius:10px;
                                display:flex;
                                align-items:center;
                                justify-content:center;
                                color:#b0b0b0;
                                text-align:center;
                            ">
                                Poster unavailable
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        f'<div class="movie-card-title">{title}</div>',
                        unsafe_allow_html=True,
                    )

                    genres = format_genres(
                        local_row.get("genres")
                    )

                    display_metadata(
                        meta,
                        genres=genres,
                    )

                    st.markdown(
                        f'<div class="similarity-label">'
                        f'🎯 Similarity: {score * 100:.1f}%'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.progress(
                        min(max(score, 0.0), 1.0)
                    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
    <b>CineMatch</b> | Movie Recommendation System<br><br>
    This product uses the TMDB API but is not endorsed
    or certified by TMDB.
    </div>
    """,
    unsafe_allow_html=True,
)
