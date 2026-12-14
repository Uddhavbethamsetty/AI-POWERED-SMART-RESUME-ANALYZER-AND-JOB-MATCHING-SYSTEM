"""Tests for job matching (all/partial/zero skills, empty JD, multi-JD ranking, multi-resume ranking)."""

import pytest

from modules.job_matcher import (
    JobMatchError,
    match_resume_to_job,
    rank_jobs_for_resume,
    rank_resumes_for_job,
)
from modules.recommendation_engine import generate_skill_gap_and_recommendations
from modules.resume_parser import parse_resume_text

TARGET_JD = (
    "Looking for a Python Backend Developer with strong skills in Python, Flask, SQL, "
    "PostgreSQL, REST API, Docker, Git, and Pytest for building web microservices."
)


def test_resume_with_all_required_skills():
    resume = parse_resume_text(
        "Ananya Rao\nananya@example.com | +91 9876501234\n"
        "B.Tech Computer Science\n"
        "3+ years of experience as a Python Backend Developer.\n"
        "Skills: Python, Flask, SQL, PostgreSQL, REST API, Docker, Git, Pytest, Linux.\n"
        "Built scalable Flask web microservices backed by PostgreSQL and Docker.",
        filename="all_skills.pdf",
    )
    match = match_resume_to_job(resume, "Python Backend Developer", TARGET_JD)
    assert match["skill_match_percentage"] == 100.0
    assert match["missing_skills"] == []
    assert match["overall_match_percentage"] >= 75.0
    assert match["tfidf_cosine_similarity"] > 0.15

    rec = generate_skill_gap_and_recommendations(resume, match)
    assert rec["missing_skill_count"] == 0
    assert rec["matched_skill_count"] == len(match["required_skills"])


def test_resume_with_partial_required_skills():
    resume = parse_resume_text(
        "Kiran Das\nkiran@example.com\n"
        "B.Sc Computer Science\n"
        "Skills: Python, SQL, Git.\n"
        "Developed academic database scripts in Python and SQL.",
        filename="partial_skills.pdf",
    )
    match = match_resume_to_job(resume, "Python Backend Developer", TARGET_JD)
    assert 0.0 < match["skill_match_percentage"] < 100.0
    assert len(match["matched_skills"]) >= 2
    assert len(match["missing_skills"]) >= 3
    assert 20.0 <= match["overall_match_percentage"] <= 75.0


def test_resume_with_no_matching_skills():
    resume = parse_resume_text(
        "Meera Nair\nmeera@example.com\n"
        "Diploma in Culinary Arts\n"
        "Head Pastry Chef managing bakery inventory, cake decoration, kitchen hygiene, and menu planning.",
        filename="no_skills.pdf",
    )
    match = match_resume_to_job(resume, "Python Backend Developer", TARGET_JD)
    assert match["matched_skills"] == []
    assert match["skill_match_percentage"] == 0.0
    assert match["overall_match_percentage"] < 20.0
    assert len(match["missing_skills"]) == len(match["required_skills"])


def test_empty_job_description_raises_error():
    resume = parse_resume_text(
        "Test Candidate\nSkills: Python, Flask, SQL, Git, Docker, Pytest, REST API",
        filename="test.pdf",
    )
    with pytest.raises(JobMatchError):
        match_resume_to_job(resume, "Empty JD", "   ")


def test_rank_multiple_jobs_for_one_resume():
    resume = parse_resume_text(
        "Dev Patel\ndev@example.com\n"
        "B.Tech CSE\n"
        "Skills: Python, Scikit-learn, Pandas, NumPy, NLTK, spaCy, TF-IDF, Machine Learning, NLP, Jupyter, Git.\n"
        "Built NLP text classifiers and ML pipelines in Python.",
        filename="ml_resume.pdf",
    )
    jobs = [
        {
            "id": "chef",
            "title": "Executive Chef",
            "description": "Manage kitchen staff, culinary menus, food safety, baking, and catering operations.",
        },
        {
            "id": "ml",
            "title": "NLP & Machine Learning Engineer",
            "description": "Build NLP models using Python, Scikit-learn, Pandas, NumPy, NLTK, spaCy, TF-IDF, and Machine Learning.",
        },
        {
            "id": "frontend",
            "title": "Frontend Developer",
            "description": "Develop UI using HTML5, CSS3, React, TypeScript, Figma, and Python scripting.",
        },
    ]
    ranking = rank_jobs_for_resume(resume, jobs)
    assert ranking["total_jobs_compared"] == 3
    assert ranking["best_match"]["job_id"] == "ml"
    scores = [j["overall_match_percentage"] for j in ranking["ranked_jobs"]]
    assert scores == sorted(scores, reverse=True)


def test_rank_multiple_resumes_against_single_job():
    r_strong = parse_resume_text(
        "Strong Candidate\nSkills: Python, Flask, SQL, PostgreSQL, REST API, Docker, Git, Pytest.\nBuilt Flask microservices.",
        filename="strong.pdf",
    )
    r_weak = parse_resume_text(
        "Weak Candidate\nSkills: Accounting, QuickBooks, Auditing, Taxation.\nManaged corporate ledger.",
        filename="weak.pdf",
    )
    ranked = rank_resumes_for_job([r_weak, r_strong], "Python Backend Developer", TARGET_JD)
    assert len(ranked) == 2
    assert ranked[0]["candidate_name"] == "Strong Candidate"
    assert ranked[0]["overall_match_percentage"] > ranked[1]["overall_match_percentage"]
