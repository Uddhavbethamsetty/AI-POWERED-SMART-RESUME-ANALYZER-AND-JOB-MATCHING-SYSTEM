"""Tests for NLP preprocessing, skill extraction, education, and experience modules."""

from modules.nlp_processor import clean_text, extract_keywords, get_nlp_summary, preprocess_for_nlp
from modules.skill_extractor import extract_education, extract_experience, extract_skills


def test_nlp_cleaning_preserves_tech_tokens():
    raw = "Proficient in C++, C#, .NET, Node.js, CI/CD, and Python! Email: test@example.com https://example.com"
    cleaned = clean_text(raw)
    assert "cplusplus" in cleaned
    assert "csharp" in cleaned
    assert "dotnet" in cleaned
    assert "nodejs" in cleaned
    assert "cicd" in cleaned
    assert "test@example.com" not in cleaned
    assert "https://example.com" not in cleaned


def test_preprocess_and_keywords():
    text = (
        "Python developer experienced in Flask web APIs, Scikit-learn machine learning models, "
        "SQL databases, and Docker deployments."
    )
    processed = preprocess_for_nlp(text)
    assert "python" in processed
    assert "flask" in processed
    assert "the" not in processed.split()

    keywords = extract_keywords(text, top_n=10)
    assert len(keywords) > 0
    summary = get_nlp_summary(text)
    assert summary["raw_word_count"] > 10
    assert summary["processed_token_count"] > 5


def test_skill_extraction_taxonomy():
    text = (
        "Technical Skills: Python, C++, C#, JavaScript, React, Bootstrap, Flask, "
        "Scikit-learn, Pandas, NLTK, PostgreSQL, Docker, AWS, Git, Pytest, Communication."
    )
    result = extract_skills(text)
    skills = set(result["all_skills"])
    for expected in [
        "Python", "C++", "C#", "JavaScript", "React", "Bootstrap", "Flask",
        "Scikit-learn", "Pandas", "NLTK", "PostgreSQL", "Docker", "AWS", "Git", "Pytest", "Communication",
    ]:
        assert expected in skills, f"Expected {expected} to be extracted"

    assert "Communication" in result["soft_skills"]
    assert "Python" in result["technical_skills"]


def test_education_and_experience_extraction():
    text = (
        "Education: Bachelor of Technology in Computer Science, 2020 - 2024\n"
        "Work Experience:\n"
        "Software Engineer (2022 - Present)\n"
        "4+ years of experience building scalable Flask microservices.\n"
    )
    edu = extract_education(text)
    exp = extract_experience(text)
    assert len(edu) >= 1
    assert exp["years"] >= 4.0
    assert exp["has_experience_section"] is True
