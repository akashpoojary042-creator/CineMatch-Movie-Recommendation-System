
# 🎬 CineMatch – Movie Recommendation System

A content-based Movie Recommendation System built using Python, Machine Learning, Streamlit, and The Movie Database (TMDB) API.

Discover movies similar to your favourite films with an interactive and user-friendly web application.

---

## 🖥️ Application Preview

### Movie Selection

Select a movie and explore its information, including poster, genres, and overview.

### Recommendations

Discover similar movies displayed in interactive recommendation cards with posters and similarity scores.

> Add your application screenshots to the `assets/` folder and uncomment the following lines:
>
> `![CineMatch Application](assets/cinematch-preview.png)`

---

## 🚀 Features

- 🎥 Content-based movie recommendations
- 🔍 Search and select movies
- 🎞️ Movie posters using TMDB API
- ⭐ Movie ratings and release years
- 🎭 Genre information
- 🎯 Similarity score visualization
- 🎚️ Adjustable recommendation count
- 🎚️ Minimum similarity filtering
- 🌙 Dark-themed interactive interface

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Requests
- TMDB API

---

## 🧠 Machine Learning Approach

CineMatch uses content-based filtering to recommend movies based on similarities between their features.

The recommendation workflow:

1. Movie dataset preprocessing
2. Feature extraction and vectorization
3. Similarity calculation using cosine similarity
4. Ranking movies by similarity
5. Displaying recommended movies through Streamlit

---

## 📂 Project Structure

```text
CineMatch-Movie-Recommendation-System/
│
├── Data/
│   ├── Raw/
│   └── Processed/
│
├── Models/
│   ├── count_vectorizer.pkl
│   └── movie_data.pkl
│
├── Notebooks/
│   └── movie_analysis.ipynb
│
├── .streamlit/
│   └── secrets.toml
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Note: The large similarity matrix is excluded from this repository and must be supplied separately for the current app to run.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/akashpoojary042-creator/CineMatch-Movie-Recommendation-System.git
```

### 2. Navigate to the project

```bash
cd CineMatch-Movie-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 TMDB API Configuration

CineMatch uses TMDB to retrieve movie posters.

Create a `.streamlit/secrets.toml` file:

```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
```

Replace the placeholder with your own TMDB API key.

Never upload your API key or `secrets.toml` to GitHub.

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 📸 Application Preview

Screenshots will be added here.

---

## 🎯 Project Objective

The goal of CineMatch is to demonstrate practical implementation of content-based recommendation techniques, data preprocessing, similarity computation, API integration, and interactive application development.

---

## ⚠️ Disclaimer

This product uses the TMDB API but is not endorsed or certified by TMDB.

Movie data and images are provided by TMDB.

---

## 👨‍💻 Author

**Akash Poojary**

- GitHub: [akashpoojary042-creator](https://github.com/akashpoojary042-creator)
- LinkedIn: [Akash Poojary](https://www.linkedin.com/in/akash-poojary-a30985347/)

---

⭐ If you find this project interesting, consider starring the repository!
