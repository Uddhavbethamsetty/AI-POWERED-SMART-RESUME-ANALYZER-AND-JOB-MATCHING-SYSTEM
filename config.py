"""Application configuration for AI-Powered Smart Resume Analyzer and Job Matching System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Dataset paths (Kaggle Resume Dataset)
DATASET_DIR = BASE_DIR / "dataset"
DATASET_CSV_PATH = DATASET_DIR / "Resume" / "Resume.csv"
DATASET_PDF_DIR = DATASET_DIR / "data" / "data"

# Trained ML artifacts
MODEL_DIR = BASE_DIR / "models"
CLASSIFIER_PATH = MODEL_DIR / "resume_classifier.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"

# Sample data directory
DATA_DIR = BASE_DIR / "data"
SAMPLE_RESUMES_DIR = DATA_DIR / "sample_resumes"

# Upload & validation settings
UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB max upload size
MIN_RESUME_TEXT_LENGTH = 40
MIN_JOB_DESCRIPTION_LENGTH = 20

# Flask server settings
SECRET_KEY = "ai-resume-analyzer-local-dev-key"
DEBUG = False
HOST = "127.0.0.1"
PORT = 5000
