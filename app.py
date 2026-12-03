
import os
import pickle
import html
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
    page_title="CineMatch | Discover Cinema",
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

MODEL_DIR.mkdir(exist_ok=True)


# =========================================================
# PREMIUM CINEMATIC CSS
# =========================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

:root {
    --accent: #e50946;
    --accent2: #ff477e;
    --surface: #15151c;
    --surface2: #1c1c25;
    --muted: #a1a1b3;
    --text: #f8f8fc;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(229,9,70,.10), transparent 35%),
        radial-gradient(ellipse at 85% 15%, rgba(100,60,180,.08), transparent 30%),
        #0b0b10;
    color: var(--text);
}

.block-container {
    max-width: 1550px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: -.5px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14141b, #101015);
    border-right: 1px solid rgba(255,255,255,.07);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Outfit', sans-serif;
}

[data-testid="stSidebar"] p {
    color: #b8b8c6;
    line-height: 1.7;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Brand */

.brand {
    display: flex;
    align-items: center;
    gap: 13px;
    margin-bottom: 8px;
}

.brand-icon {
    width: 52px;
    height: 52px;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 27px;
    background: linear-gradient(135deg, #f20b4c, #8c123c);
    box-shadow: 0 8px 35px rgba(229,9,70,.25);
}

.brand-title {
    font-family: 'Outfit', sans-serif;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1.5px;
    line-height: 1;
}

.brand-title span {
    color: #ff315f;
}

.brand-caption {
    color: #9292a4;
    font-size: 13px;
    margin-top: 7px;
    letter-spacing: .4px;
}

.eyebrow {
    text-transform: uppercase;
    letter-spacing: 2.5px;
    color: #ff527a;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(30px, 4vw, 54px);
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -1.5px;
    margin-bottom: 12px;
}

.hero-title span {
    background: linear-gradient(90deg, #ff456f, #ff9b8c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-desc {
    color: #a5a5b5;
    font-size: 15px;
    line-height: 1.8;
    max-width: 620px;
}

.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 26px;
    font-weight: 750;
    letter-spacing: -.5px;
}

.section-subtitle {
    color: #9999aa;
    font-size: 13px;
    margin-top: -10px;
    margin-bottom: 22px;
}

.pill {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    background: rgba(229,9,70,.13);
    border: 1px solid rgba(255,70,115,.25);
    color: #ff7897;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .8px;
}

/* Search and inputs */

div[data-baseweb="select"] > div {
    background: #17171f !important;
    border: 1px solid #30303b !important;
    border-radius: 12px !important;
    min-height: 48px;
}

div[data-baseweb="select"] > div:hover {
    border-color: #e50946 !important;
}

.stSlider > div > div > div > div {
    background-color: #e50946 !important;
}

/* Buttons */

.stButton > button {
    border-radius: 12px !important;
    min-height: 46px;
    font-weight: 700 !important;
    border: 1px solid rgba(255,255,255,.09) !important;
    transition: all .2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #e50946, #ff426b) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 8px 25px rgba(229,9,70,.18);
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 35px rgba(229,9,70,.3);
}

/* Movie poster image */

div[data-testid="stImage"] img {
    border-radius: 13px;
    transition: transform .25s ease, box-shadow .25s ease;
}

div[data-testid="stImage"] img:hover {
    transform: translateY(-4px);
    box-shadow: 0 15px 40px rgba(0,0,0,.4);
}

/* Movie card */

.movie-card {
    background: linear-gradient(180deg, #191922, #131319);
    border: 1px solid rgba(255,255,255,.065);
    border-radius: 15px;
    padding: 13px;
    margin-top: 9px;
    transition: border-color .2s ease, transform .2s ease;
}

.movie-card:hover {
    border-color: rgba(255,70,115,.4);
    transform: translateY(-3px);
}

.movie-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 16px;
    line-height: 1.4;
    min-height: 46px;
    margin: 7px 0;
}

.movie-meta {
    color: #aaaaba;
    font-size: 12px;
    line-height: 1.9;
}

.score-label {
    color: #ff7897;
    font-size: 12px;
    font-weight: 800;
    margin-top: 12px;
}

/* Selected movie panel */

.selected-panel {
    background:
        radial-gradient(ellipse at top right, rgba(229,9,70,.12), transparent 45%),
        linear-gradient(140deg, #191920, #111116);
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 20px;
    padding: 22px;
}

.selected-heading {
    font-family: 'Outfit', sans-serif;
    font-size: 30px;
    font-weight: 800;
    line-height: 1.2;
    margin: 8px 0 14px;
}

.selected-overview {
    color: #b6b6c4;
    font-size: 14px;
    line-height: 1.85;
    margin-top: 18px;
}

.stat-chip {
    display: inline-block;
    background: #23232d;
    border: 1px solid #33333e;
    color: #dedee8;
    padding: 7px 10px;
    border-radius: 9px;
    font-size: 12px;
    margin: 3px 4px 3px 0;
}

hr {
    border-color: rgba(255,255,255,.08) !important;
}

.empty-state {
    padding: 35px 20px;
    background: #15151c;
    border: 1px dashed #383844;
    border-radius: 16px;
    color: #aaaaba;
    text-align: center;
}

.footer {
    border-top: 1px solid rgba(255,255,255,.07);
    padding-top: 24px;
    margin-top: 50px;
    color: #777786;
    font-size: 12px;
    text-align: center;
    line-height: 2;
}

</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# TMDB
# =========================================================

def credentials():

    try:
        api = str(st.secrets.get("TMDB_API_KEY", "")).strip()
        token = str(st.secrets.get("TMDB_ACCESS_TOKEN", "")).strip()
    except Exception:
        api = ""
        token = ""

    api = api or os.getenv("TMDB_API_KEY", "")
    token = token or os.getenv("TMDB_ACCESS_TOKEN", "")

    return api, token


def tmdb_get(endpoint, params=None):

    api, token = credentials()

    headers = {}
    params = dict(params or {})

    if token:
        headers["Authorization"] = f"Bearer {token}"
    elif api:
        params["api_key"] = api
    else:
        return None

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/" + endpoint,
            params=params,
            headers=headers,
            timeout=15,
        )

        if response.status_code == 200:
            return response.json()

    except requests.RequestException:
        pass

    return None


@st.cache_data(ttl=86400, show_spinner=False)
def tmdb_search(title):

    result = tmdb_get(
        "search/movie",
        {"query": title, "language": "en-US"},
    )

    if not result:
        return {}

    items = result.get("results", [])

    if not items:
        return {}

    exact = next(
        (
            m for m in items
            if m.get("title", "").lower() == title.lower()
        ),
        None,
    )

    return exact or items[0]


@st.cache_data(ttl=86400, show_spinner=False)
def tmdb_details(movie_id):

    if not movie_id:
        return {}

    return tmdb_get(
        f"movie/{movie_id}",
        {"language": "en-US"},
    ) or {}


@st.cache_data(ttl=86400, show_spinner=False)
def movie_info(title):

    search = tmdb_search(title)
    movie_id = search.get("id")
    details = tmdb_details(movie_id) if movie_id else {}

    poster = (
        details.get("poster_path")
        or search.get("poster_path")
    )

    poster_url = (
        "https://image.tmdb.org/t/p/w500" + poster
        if poster else None
    )

    release = (
        details.get("release_date")
        or search.get("release_date")
        or ""
    )

    genres = details.get("genres") or []

    genre_names = [
        g.get("name")
        for g in genres
        if isinstance(g, dict) and g.get("name")
    ]

    return {
        "poster": poster_url,
        "year": release[:4] if release else "N/A",
        "rating": details.get("vote_average") or search.get("vote_average"),
        "runtime": details.get("runtime"),
        "popularity": details.get("popularity") or search.get("popularity"),
        "genres": genre_names,
        "overview": details.get("overview") or search.get("overview") or "",
    }


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_movie_data():

    if not MOVIE_DATA_PATH.exists():
        raise FileNotFoundError(
            "Models/movie_data.pkl was not found in repository."
        )

    with open(MOVIE_DATA_PATH, "rb") as file:
        data = pickle.load(file)

    if isinstance(data, pd.DataFrame):
        movies = data.copy()
    else:
        movies = pd.DataFrame(data)

    if "title" not in movies.columns:
        raise ValueError("Movie database does not have a title column.")

    movies["title"] = movies["title"].astype(str)

    return movies.reset_index(drop=True)


def download_similarity():

    if SIMILARITY_PATH.exists():
        if SIMILARITY_PATH.stat().st_size > 100_000_000:
            return SIMILARITY_PATH

        SIMILARITY_PATH.unlink()

    temp = MODEL_DIR / "similarity.download"

    with requests.get(
        HF_MODEL_URL,
        stream=True,
        timeout=(30, 600),
    ) as response:

        response.raise_for_status()

        with open(temp, "wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)

    if temp.stat().st_size < 100_000_000:
        temp.unlink(missing_ok=True)
        raise ValueError(
            "Hugging Face download was incomplete or returned an error page."
        )

    temp.replace(SIMILARITY_PATH)

    return SIMILARITY_PATH


@st.cache_resource(show_spinner="Preparing recommendation engine...")
def load_similarity():

    path = download_similarity()
    matrix = joblib.load(path)

    if not isinstance(matrix, np.ndarray):
        matrix = np.asarray(matrix)

    if matrix.shape != (4803, 4803):
        raise ValueError(
            f"Similarity matrix dimensions incorrect: {matrix.shape}"
        )

    return matrix


# =========================================================
# HELPERS
# =========================================================

def genres_from_row(row):

    value = row.get("genres", [])

    if isinstance(value, str):

        try:
            import json
            value = json.loads(value)
        except Exception:
            try:
                import ast
                value = ast.literal_eval(value)
            except Exception:
                return value

    if isinstance(value, list):

        names = []

        for item in value:

            if isinstance(item, dict):
                if item.get("name"):
                    names.append(item["name"])

            elif isinstance(item, str):
                names.append(item)

        return ", ".join(names) if names else "Genre unavailable"

    return "Genre unavailable"


def safe_number(value, suffix=""):

    try:
        if value is None or pd.isna(value):
            return "N/A"

        return f"{float(value):.1f}{suffix}"

    except Exception:
        return "N/A"


def recommend(title, movies, similarity, count, threshold):

    matches = movies.index[
        movies["title"].str.lower() == title.lower()
    ].tolist()

    if not matches:
        return []

    idx = matches[0]
    scores = similarity[idx]
    sorted_ids = np.argsort(scores)[::-1]

    results = []

    for movie_idx in sorted_ids:

        movie_idx = int(movie_idx)

        if movie_idx == idx:
            continue

        if movie_idx >= len(movies):
            continue

        score = float(scores[movie_idx])

        if score < threshold:
            continue

        results.append(
            (movie_idx, score)
        )

        if len(results) >= count:
            break

    return results


# =========================================================
# LOAD APP
# =========================================================

try:
    movies = load_movie_data()
    similarity = load_similarity()

    if len(movies) != similarity.shape[0]:
        st.error(
            "The movie dataset and similarity model have different sizes."
        )
        st.stop()

except Exception as error:
    st.error("CineMatch could not initialize.")
    st.exception(error)
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🎬</div>
            <div>
                <div class="brand-title">Cine<span>Match</span></div>
                <div class="brand-caption">YOUR PERSONAL CINEMA GUIDE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### ⚙️ Discovery Settings")

    count = st.slider(
        "Recommendations",
        4,
        20,
        12,
        1,
    )

    threshold = st.slider(
        "Minimum similarity",
        0,
        100,
        0,
        5,
    )

    st.caption(
        "Higher similarity values return closer content matches."
    )

    st.divider()

    st.markdown("### ✨ About CineMatch")

    st.write(
        "A personalized movie discovery experience powered by "
        "content-based filtering and cosine similarity."
    )

    st.markdown(
        """
        <span class="pill">PYTHON</span>
        <span class="pill">MACHINE LEARNING</span>
        <span class="pill">STREAMLIT</span>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("Movie posters and metadata powered by TMDB.")


# =========================================================
# HERO
# =========================================================

hero_left, hero_right = st.columns([1.6, 1], vertical_alignment="center")

with hero_left:

    st.markdown(
        """
        <div class="eyebrow">YOUR NEXT FAVORITE MOVIE STARTS HERE</div>
        <div class="hero-title">
            Find films you'll<br>
            <span>fall in love with.</span>
        </div>
        <div class="hero-desc">
            Discover hidden gems and cinematic favorites.
            Pick a movie you love and let CineMatch find
            your next obsession.
        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_right:

    st.markdown(
        """
        <div style="text-align:right;padding:15px 10px;">
            <span class="pill">✦ PERSONALIZED DISCOVERY</span>
            <div style="font-size:45px;margin-top:15px;">🍿 🎞️ ✨</div>
            <div style="color:#888899;font-size:13px;">
                Explore. Discover. Watch.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# MOVIE SEARCH
# =========================================================

st.markdown(
    '<div class="section-title">🔎 Choose your starting movie</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-subtitle">'
    'Search thousands of movies to begin your discovery journey.'
    '</div>',
    unsafe_allow_html=True,
)

titles = sorted(movies["title"].dropna().unique().tolist())

selected = st.selectbox(
    "Search movie",
    titles,
    index=None,
    placeholder="Type a movie title...",
    label_visibility="collapsed",
)


# =========================================================
# SELECTED MOVIE
# =========================================================

if selected:

    row = movies[
        movies["title"].str.lower() == selected.lower()
    ].iloc[0]

    info = movie_info(selected)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="eyebrow">YOUR CINEMATIC PICK</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        poster_col, detail_col = st.columns(
            [1, 2.7],
            vertical_alignment="center",
        )

        with poster_col:

            if info["poster"]:
                st.image(info["poster"], width=300)
            else:
                st.markdown(
                    '<div class="empty-state">🎬<br>Poster unavailable</div>',
                    unsafe_allow_html=True,
                )

        with detail_col:

            st.markdown(
                f'<div class="selected-heading">'
                f'{html.escape(selected)}</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<span class="pill">🎞️ {html.escape(str(info["year"]))}</span>',
                unsafe_allow_html=True,
            )

            st.markdown("<br><br>", unsafe_allow_html=True)

            st.markdown(
                f'<span class="stat-chip">⭐ Rating '
                f'{safe_number(info["rating"])}/10</span>'
                f'<span class="stat-chip">⏱️ '
                f'{str(info["runtime"] or "N/A")} min</span>'
                f'<span class="stat-chip">📈 Popularity '
                f'{safe_number(info["popularity"])}</span>',
                unsafe_allow_html=True,
            )

            genres = info["genres"] or []

            if genres:
                st.markdown(
                    "🎭 " + " · ".join(genres[:5])
                )
            else:
                st.markdown(
                    "🎭 " + genres_from_row(row)
                )

            overview = info["overview"]

            if not overview:
                overview = str(row.get("overview", ""))

            if overview and overview != "nan":
                st.markdown(
                    f'<div class="selected-overview">'
                    f'{html.escape(overview)}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "✨  DISCOVER SIMILAR MOVIES",
        type="primary",
        use_container_width=True,
    ):

        results = recommend(
            selected,
            movies,
            similarity,
            count,
            threshold / 100,
        )

        st.session_state["premium_results"] = results
        st.session_state["premium_selected"] = selected

    st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# RECOMMENDATIONS
# =========================================================

if (
    selected
    and st.session_state.get("premium_selected") == selected
    and "premium_results" in st.session_state
):

    results = st.session_state["premium_results"]

    st.markdown("---")

    title_col, badge_col = st.columns([3, 1])

    with title_col:

        st.markdown(
            '<div class="section-title">🍿 Curated for your taste</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="section-subtitle">'
            f'Because you liked <b>{html.escape(selected)}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with badge_col:

        st.markdown(
            '<div style="text-align:right">'
            '<span class="pill">AI-POWERED MATCHES</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    if not results:

        st.markdown(
            """
            <div class="empty-state">
                <h3>No close matches found</h3>
                Try lowering the minimum similarity threshold.
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        for start in range(0, len(results), 4):

            batch = results[start:start + 4]
            cols = st.columns(4, gap="medium")

            for col, (movie_idx, score) in zip(cols, batch):

                with col:

                    movie = movies.iloc[movie_idx]
                    title = str(movie["title"])
                    info = movie_info(title)

                    with st.container(border=True):

                        if info["poster"]:

                            st.image(
                                info["poster"],
                                use_container_width=True,
                            )

                        else:

                            st.markdown(
                                """
                                <div class="empty-state">
                                🎬<br><br>Poster unavailable
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.markdown(
                            f'<div class="movie-title">'
                            f'{html.escape(title)}</div>',
                            unsafe_allow_html=True,
                        )

                        st.markdown(
                            f'<div class="movie-meta">'
                            f'🗓️ {html.escape(str(info["year"]))}<br>'
                            f'⭐ {safe_number(info["rating"])}/10<br>'
                            f'🎭 {html.escape(", ".join(info["genres"][:3]) if info["genres"] else genres_from_row(movie))}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        st.markdown(
                            f'<div class="score-label">'
                            f'✦ {score * 100:.1f}% MATCH'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        st.progress(
                            min(max(float(score), 0.0), 1.0)
                        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <div style="font-size:19px;font-weight:800;color:#e9e9f2;">
            🎬 Cine<span style="color:#ff426b;">Match</span>
        </div>
        <br>
        Discover cinema beyond the ordinary.<br>
        Built with Python · Machine Learning · Streamlit · TMDB
        <br><br>
        This product uses the TMDB API but is not endorsed
        or certified by TMDB.
    </div>
    """,
    unsafe_allow_html=True,
)
