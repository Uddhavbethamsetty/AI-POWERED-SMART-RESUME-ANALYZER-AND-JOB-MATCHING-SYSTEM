# AI-Powered Smart Resume Analyzer and Job Matching System

A complete, CPU-friendly, local web application built with **Python**, **Flask**, **Scikit-learn**, **NLTK**, **PyMuPDF**, **python-docx**, **Bootstrap 5**, and **Chart.js**. It parses PDF/DOCX resumes, extracts candidate profiles and skills, predicts resume categories using a machine learning classifier trained on the Kaggle Resume Dataset (2,484 resumes across 24 categories), matches resumes against job descriptions using **TF-IDF + Cosine Similarity**, ranks multiple job roles, and generates actionable skill-gap recommendations.

---

## Project Architecture

```text
AI resume analyzer/
├── app.py                          # Flask web server & REST API endpoints
├── config.py                       # Paths, upload limits, and server settings
├── train_model.py                  # Trains & evaluates ML classifier on Resume.csv
├── requirements.txt                # Python dependencies
├── README.md                       # Setup, architecture, algorithms, and execution guide
├── dataset/
│   ├── Resume/Resume.csv           # Kaggle Resume Dataset (2,484 resumes, 24 categories)
│   └── data/data/<CATEGORY>/*.pdf  # PDF resumes by category for parsing & testing
├── models/
│   ├── resume_classifier.joblib    # Saved best ML classifier (Logistic Regression)
│   ├── tfidf_vectorizer.joblib     # Saved TF-IDF vectorizer
│   └── evaluation_metrics.json     # Accuracy, precision, recall, F1, confusion matrix
├── modules/
│   ├── resume_parser.py            # PyMuPDF (PDF) & python-docx (DOCX) parsing & validation
│   ├── nlp_processor.py            # Text cleaning, tokenization, stopword removal, lemmatization
│   ├── skill_extractor.py          # Taxonomy-based skill, education & experience extraction
│   ├── resume_classifier.py        # Category prediction & confidence scoring
│   ├── job_matcher.py              # TF-IDF Cosine Similarity & multi-job / multi-resume ranking
│   ├── recommendation_engine.py    # Skill gap breakdown & resume improvement recommendations
│   └── sample_provider.py          # Built-in & Kaggle dataset sample resume loader
├── data/
│   ├── sample_jobs.py              # Sample job descriptions across roles
│   └── sample_resumes/             # Ready-to-upload sample PDF & DOCX resumes
├── templates/
│   └── index.html                  # Single-page responsive Bootstrap 5 dashboard
├── static/
│   ├── css/style.css               # Custom theme styles (Light & Dark mode, badges, animations)
│   └── js/app.js                   # Interactive SPA logic, Fetch API, and Chart.js visualizations
└── tests/
    ├── test_parser.py              # PDF/DOCX parsing & corrupted/invalid file tests
    ├── test_nlp_and_skills.py      # NLP preprocessing & skill/education/experience tests
    ├── test_classifier.py          # ML category prediction & metrics validation tests
    ├── test_job_matcher.py         # All/partial/zero skill matching & ranking tests
    └── test_api.py                 # Flask REST API integration tests
```

---

## Core AI / ML & NLP Algorithms

1. **Resume Parsing (`PyMuPDF` & `python-docx`)**
   - Validates file extensions (`.pdf`, `.docx`), file signatures (`%PDF-`, `PK`), file size (`<= 10 MB`), and non-empty text before cleanup.
   - Extracts candidate name, email, phone, LinkedIn/GitHub links, education degrees, and work experience years/highlights.

2. **NLP Preprocessing (`NLTK` with offline fallback)**
   - Cleans URLs, emails, phone numbers, and noise while preserving technical tokens (`C++`, `C#`, `.NET`, `CI/CD`, `Node.js`).
   - Tokenizes text, removes English + resume boilerplate stopwords, and applies WordNet lemmatization.

3. **Resume Classification (`TF-IDF` + `Logistic Regression` / `Multinomial Naive Bayes`)**
   - Loads `dataset/Resume/Resume.csv` (2,483 valid non-empty resumes out of 2,484 rows across 24 categories).
   - Performs an **80/20 stratified train-test split before fitting `TfidfVectorizer`** to prevent data leakage.
   - Compares **Logistic Regression** vs **Multinomial Naive Bayes** on Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, and 24x24 Confusion Matrix, saving the top model locally.

4. **Job Matching & Multi-Job Ranking (`TF-IDF Vectorizer` + `Cosine Similarity`)**
   - Converts preprocessed resume and job description text into TF-IDF vectors (`1-2` n-grams, sublinear TF).
   - Computes Cosine Similarity (`0.0` to `1.0`), identifies overlapping TF-IDF keywords, computes required skill coverage, and produces an overall match percentage (`55%` skill coverage + `45%` scaled TF-IDF cosine similarity) with a clear explanation.

5. **Skill Gap Analysis & Recommendations**
   - Separates **Matching Skills** (green), **Missing Skills** (red), and **Recommended Complementary Skills** (blue).
   - Audits resume completeness (contact info, links, education, experience, skill breadth) and provides actionable tips.

---

## Running Locally in VS Code (Windows)

1. **Open the Project Folder in VS Code**
   - Launch VS Code and select **File -> Open Folder...** -> `AI resume analyzer`.

2. **Create / Activate a Python Environment (Optional if using Anaconda)**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If using Anaconda, select your Anaconda Python interpreter in VS Code via `Ctrl+Shift+P` -> `Python: Select Interpreter`.)*

3. **Install Dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Download NLTK Data (One-time setup)**
   ```powershell
   python -c "import nltk; [nltk.download(x) for x in ['stopwords','punkt','punkt_tab','wordnet','omw-1.4']]"
   ```

5. **Train & Evaluate the ML Resume Classifier**
   ```powershell
   python train_model.py
   ```
   *(Pre-trained artifacts are already saved in `models/`.)*

6. **Run Automated Tests**
   ```powershell
   pytest -v
   ```

7. **Start the Flask Web Application**
   ```powershell
   python app.py
   ```
   Open your browser to **http://127.0.0.1:5000**.

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the single-page dashboard |
| `GET` | `/api/health` | Returns service, dataset, and model status |
| `GET` | `/api/samples` | Returns sample job descriptions and sample/dataset resumes |
| `GET` | `/api/model-metrics` | Returns saved classifier evaluation metrics & confusion matrix |
| `POST` | `/api/analyze` | Parses uploaded PDF/DOCX or sample resume, classifies category, matches JD, and ranks jobs |
| `POST` | `/api/match` | Matches a resume against a single job description |
| `POST` | `/api/rank-jobs` | Ranks multiple job descriptions against one resume |
| `POST` | `/api/rank-resumes` | Compares and ranks multiple resumes against one job description |
