"""Train and evaluate the Kaggle Resume Dataset classification model without data leakage."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

import config
from modules.nlp_processor import preprocess_for_nlp


def train_and_evaluate(
    csv_path: Path = config.DATASET_CSV_PATH,
    model_dir: Path = config.MODEL_DIR,
) -> Dict[str, object]:
    """Load Resume.csv, preprocess, split without leakage, train models, evaluate, and save."""
    start_time = time.time()
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Resume_str", "Category"]).copy()
    df["Resume_str"] = df["Resume_str"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()

    # Filter out nearly empty rows so TF-IDF sees meaningful resume text
    df = df[df["Resume_str"].str.len() >= 30].reset_index(drop=True)

    print(f"Loaded {len(df)} valid resumes across {df['Category'].nunique()} categories.")
    print("Preprocessing resume texts with NLP pipeline...")
    df["cleaned_text"] = df["Resume_str"].apply(preprocess_for_nlp)
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)

    X = df["cleaned_text"].values
    y = df["Category"].values

    # Stratified train/test split BEFORE TF-IDF fitting to avoid any data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.85,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(
            C=3.0,
            max_iter=1000,
            random_state=42,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.2),
    }

    model_results: Dict[str, Dict[str, float]] = {}
    trained_models: Dict[str, object] = {}

    for name, clf in candidates.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        model_results[name] = {
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec, 4),
            "recall_weighted": round(rec, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_m, 4),
        }
        trained_models[name] = clf
        print(
            f"[{name}] Accuracy={acc:.4f}, Precision={prec:.4f}, "
            f"Recall={rec:.4f}, F1(weighted)={f1_w:.4f}"
        )

    best_name = max(model_results, key=lambda k: model_results[k]["f1_weighted"])
    best_model = trained_models[best_name]
    y_best_pred = best_model.predict(X_test_tfidf)

    labels = sorted(df["Category"].unique().tolist())
    cm = confusion_matrix(y_test, y_best_pred, labels=labels).tolist()
    report = classification_report(y_test, y_best_pred, output_dict=True, zero_division=0)

    category_counts = df["Category"].value_counts().to_dict()

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_dir / "resume_classifier.joblib")
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")

    metrics_payload = {
        "dataset_total_rows": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_categories": len(labels),
        "categories": labels,
        "category_counts": {k: int(v) for k, v in category_counts.items()},
        "best_model_name": best_name,
        "best_metrics": model_results[best_name],
        "model_comparison": model_results,
        "confusion_matrix": cm,
        "per_class_report": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1_score": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
            if lbl in report
        },
        "training_seconds": round(time.time() - start_time, 2),
    }

    with (model_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved best model ({best_name}) and evaluation metrics to {model_dir}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
