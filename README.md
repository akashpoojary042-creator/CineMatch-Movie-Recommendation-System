
# 🎬 CineMatch – Movie Recommendation System

A content-based Movie Recommendation System built using Python, Machine Learning, Streamlit, and The Movie Database (TMDB) API.

Discover movies similar to your favourite films through an interactive and user-friendly web application.

## 🌐 Live Demo

🚀 **Try CineMatch:**  
https://cinematch-movie-recommendation-system-hu2a3qggbzecbj55gj6u9x.streamlit.app/

---

## 🖥️ Application Preview

Select a movie, explore its details, and discover recommendations with posters, ratings, and similarity scores.

<!-- Add a screenshot after uploading it to your repository -->
<!-- ![CineMatch Preview](assets/cinematch-preview.png) -->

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
- 📱 Interactive Streamlit web application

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

CineMatch uses **content-based filtering** to recommend movies based on similarities between their features.

### Recommendation Workflow

1. Movie dataset preprocessing
2. Feature extraction and vectorization
3. Similarity calculation using cosine similarity
4. Ranking movies based on similarity
5. Displaying recommendations through Streamlit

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

**Note:** The large similarity matrix is hosted separately on Hugging Face and downloaded by the application when required.

🤗 **Model Repository:**  
https://huggingface.co/akashpoojary042/CineMatch-Movie-Recommendation-System

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/akashpoojary042-creator/CineMatch-Movie-Recommendation-System.git
```

### 2. Navigate to the Project

```bash
cd CineMatch-Movie-Recommendation-System
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 TMDB API Configuration

CineMatch uses TMDB to retrieve movie posters and related movie information.

Create a `.streamlit/secrets.toml` file:

```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
```

Replace the placeholder with your own TMDB API key.

**Important:** Never upload your API key or `secrets.toml` file to GitHub.

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📸 Screenshots

Application screenshots will be added here to demonstrate the movie selection interface and recommendation results.

---

## 🎯 Project Objective

The objective of CineMatch is to demonstrate practical implementation of:

- Content-based recommendation techniques
- Data preprocessing and feature engineering
- Similarity computation
- API integration
- Interactive web application development
- Machine Learning deployment

---

## ⚠️ Disclaimer

This product uses the TMDB API but is not endorsed or certified by TMDB.

Movie data and images are provided by TMDB.

---

## 👨‍💻 Author

**Akash Poojary**

- GitHub: https://github.com/akashpoojary042-creator
- LinkedIn: https://www.linkedin.com/in/akash-poojary-a30985347/

---

⭐ If you find this project interesting, consider starring the repository!
