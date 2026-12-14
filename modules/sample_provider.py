"""Sample resumes and dataset PDF/CSV loader for interactive testing and demos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import config
from modules.resume_parser import extract_text_from_file

FEATURED_DATASET_CATEGORIES = [
    "INFORMATION-TECHNOLOGY",
    "ENGINEERING",
    "FINANCE",
    "DESIGNER",
    "HR",
    "ACCOUNTANT",
    "SALES",
    "HEALTHCARE",
]

BUILTIN_TEXT_SAMPLES: List[Dict[str, str]] = [
    {
        "id": "builtin_python_ml",
        "label": "Sample: Python & ML Engineer (Strong Tech Profile)",
        "category": "INFORMATION-TECHNOLOGY",
        "source": "Built-in Sample",
        "text": (
            "Aarav Sharma\n"
            "Email: aarav.sharma@example.com | Phone: +91 9876543210\n"
            "LinkedIn: linkedin.com/in/aaravsharma | GitHub: github.com/aaravsharma\n\n"
            "SUMMARY\n"
            "Python Developer and Machine Learning Engineer with 3+ years of experience building "
            "Flask web APIs, NLP pipelines, and Scikit-learn classification models.\n\n"
            "EDUCATION\n"
            "B.Tech in Computer Science and Engineering, National Institute of Technology (2018 - 2022)\n\n"
            "TECHNICAL SKILLS\n"
            "Programming: Python, SQL, JavaScript, HTML5, CSS3, Bootstrap\n"
            "AI/ML & NLP: Scikit-learn, Pandas, NumPy, NLTK, spaCy, TF-IDF, Machine Learning, NLP, "
            "Data Science, Data Visualization, Matplotlib, Seaborn, Jupyter\n"
            "Backend & DevOps: Flask, REST API, PostgreSQL, SQLite, Docker, Git, GitHub, Pytest, Linux, CI/CD\n"
            "Soft Skills: Problem Solving, Communication, Teamwork, Agile\n\n"
            "WORK EXPERIENCE\n"
            "Software Engineer - AI Systems (2022 - Present)\n"
            "- Built end-to-end resume parsing and job matching microservices using Python, Flask, PyMuPDF, and Scikit-learn.\n"
            "- Improved document classification F1-score by 14% using TF-IDF n-grams and Logistic Regression.\n"
            "- Containerized REST APIs with Docker and automated regression testing with Pytest and GitHub Actions.\n"
        ),
    },
    {
        "id": "builtin_fullstack",
        "label": "Sample: Full-Stack Web Developer (React + Node.js)",
        "category": "INFORMATION-TECHNOLOGY",
        "source": "Built-in Sample",
        "text": (
            "Priya Nair\n"
            "Email: priya.nair@example.com | Phone: (415) 555-0198\n"
            "LinkedIn: linkedin.com/in/priyanair | GitHub: github.com/priyanair\n\n"
            "SUMMARY\n"
            "Full-Stack Web Developer with 2+ years of experience designing responsive single-page applications.\n\n"
            "EDUCATION\n"
            "B.E. in Information Technology, Pune University (2019 - 2023)\n\n"
            "TECHNICAL SKILLS\n"
            "Frontend: HTML5, CSS3, JavaScript, TypeScript, Bootstrap, Tailwind CSS, React, Next.js, Responsive Design\n"
            "Backend & Databases: Node.js, Express.js, REST API, MongoDB, PostgreSQL, Git, GitHub\n"
            "Practices: Agile, Scrum, Unit Testing, Communication, Leadership\n\n"
            "WORK EXPERIENCE\n"
            "Full-Stack Developer, CloudCraft Labs (2023 - Present)\n"
            "- Engineered customer analytics dashboards with React, Bootstrap, and Chart.js.\n"
            "- Built Express.js and MongoDB REST APIs serving 50k+ daily requests.\n"
        ),
    },
]


def list_sample_resumes() -> List[Dict[str, str]]:
    """Return built-in sample resumes plus featured PDFs from the Kaggle dataset."""
    samples: List[Dict[str, str]] = [
        {
            "id": item["id"],
            "label": item["label"],
            "category": item["category"],
            "source": item["source"],
        }
        for item in BUILTIN_TEXT_SAMPLES
    ]

    # Include generated PDF/DOCX samples if present in data/sample_resumes
    if config.SAMPLE_RESUMES_DIR.exists():
        for file_path in sorted(config.SAMPLE_RESUMES_DIR.iterdir()):
            if file_path.suffix.lower() in {".pdf", ".docx"}:
                samples.append(
                    {
                        "id": f"file:{file_path.name}",
                        "label": f"Sample File: {file_path.name}",
                        "category": "SAMPLE-FILE",
                        "source": file_path.suffix.upper().lstrip("."),
                    }
                )

    # Include real PDF resumes from the Kaggle Resume Dataset
    if config.DATASET_PDF_DIR.exists():
        for cat in FEATURED_DATASET_CATEGORIES:
            cat_dir = config.DATASET_PDF_DIR / cat
            if not cat_dir.exists():
                continue
            pdfs = sorted(cat_dir.glob("*.pdf"))[:2]
            for pdf_path in pdfs:
                samples.append(
                    {
                        "id": f"dataset:{cat}/{pdf_path.name}",
                        "label": f"Kaggle Dataset ({cat}): {pdf_path.name}",
                        "category": cat,
                        "source": "Kaggle Dataset PDF",
                    }
                )

    return samples


def load_sample_resume_text(sample_id: str) -> tuple[str, str]:
    """Load raw text and filename for a given sample_id."""
    for item in BUILTIN_TEXT_SAMPLES:
        if item["id"] == sample_id:
            return item["text"], f"{item['id']}.txt"

    if sample_id.startswith("file:"):
        filename = Path(sample_id.split(":", 1)[1]).name
        target = config.SAMPLE_RESUMES_DIR / filename
        if not target.exists():
            raise FileNotFoundError(f"Sample file '{filename}' not found.")
        return extract_text_from_file(target), filename

    if sample_id.startswith("dataset:"):
        rel = sample_id.split(":", 1)[1]
        parts = Path(rel).parts
        if len(parts) != 2:
            raise ValueError("Invalid dataset sample identifier.")
        cat, pdf_name = parts
        target = (config.DATASET_PDF_DIR / cat / pdf_name).resolve()
        # Prevent path traversal outside DATASET_PDF_DIR
        if config.DATASET_PDF_DIR.resolve() not in target.parents or not target.exists():
            raise FileNotFoundError(f"Dataset PDF '{rel}' not found.")
        return extract_text_from_file(target), f"{cat}_{pdf_name}"

    raise ValueError(f"Unknown sample resume id: {sample_id}")
