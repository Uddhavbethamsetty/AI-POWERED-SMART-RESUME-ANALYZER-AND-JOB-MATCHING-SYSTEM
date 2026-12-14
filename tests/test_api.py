"""Automated Flask API endpoint tests."""

import io
from docx import Document
import pymupdf as fitz
import pytest

from app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(lines: list[str]) -> bytes:
    doc = Document()
    for ln in lines:
        doc.add_paragraph(ln)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


def test_home_health_samples_and_metrics(client):
    assert client.get("/").status_code == 200

    health = client.get("/api/health").get_json()
    assert health["success"] is True
    assert health["model_available"] is True

    samples = client.get("/api/samples").get_json()
    assert samples["success"] is True
    assert len(samples["sample_jobs"]) >= 5
    assert len(samples["sample_resumes"]) >= 5

    metrics = client.get("/api/model-metrics").get_json()
    assert metrics["success"] is True
    assert metrics["metrics"]["num_categories"] == 24


def test_analyze_pdf_and_docx_uploads(client):
    pdf_bytes = _make_pdf_bytes(
        "Vikram Mehta\nvikram@example.com | +91 9988776655\n"
        "B.Tech Computer Science\n"
        "Skills: Python, Flask, SQL, PostgreSQL, Docker, Git, Pytest, REST API\n"
        "2+ years of experience developing Flask web applications."
    )
    resp = client.post(
        "/api/analyze",
        data={
            "resume_file": (io.BytesIO(pdf_bytes), "vikram.pdf"),
            "job_title": "Python Backend Developer",
            "job_description": "Seeking Python, Flask, SQL, PostgreSQL, Docker, Git, Pytest, REST API developer.",
            "compare_all_jobs": "true",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["resume"]["candidate_name"] == "Vikram Mehta"
    assert payload["job_match"]["skill_match_percentage"] == 100.0
    assert payload["ranked_jobs"]["total_jobs_compared"] >= 7

    docx_bytes = _make_docx_bytes(
        [
            "Neha Kapoor",
            "neha@example.com",
            "Skills: HTML5, CSS3, JavaScript, React, Bootstrap, Node.js, Git",
            "Work Experience: Frontend Developer (2022 - 2025)",
        ]
    )
    resp_docx = client.post(
        "/api/analyze",
        data={
            "resume_file": (io.BytesIO(docx_bytes), "neha.docx"),
            "job_title": "Frontend Developer",
            "job_description": "Need HTML5, CSS3, JavaScript, React, Bootstrap, Git.",
        },
        content_type="multipart/form-data",
    )
    assert resp_docx.status_code == 200
    assert resp_docx.get_json()["resume"]["candidate_name"] == "Neha Kapoor"


def test_invalid_upload_and_empty_jd_return_400(client):
    bad_resp = client.post(
        "/api/analyze",
        data={"resume_file": (io.BytesIO(b"corrupt_bytes"), "bad.pdf")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400
    assert bad_resp.get_json()["success"] is False

    empty_jd_resp = client.post(
        "/api/match",
        json={"sample_resume_id": "builtin_python_ml", "job_title": "Test", "job_description": ""},
    )
    assert empty_jd_resp.status_code == 400
    assert empty_jd_resp.get_json()["success"] is False


def test_rank_jobs_and_rank_resumes_endpoints(client):
    rank_jobs_resp = client.post(
        "/api/rank-jobs",
        json={"sample_resume_id": "builtin_python_ml"},
    )
    assert rank_jobs_resp.status_code == 200
    rj_data = rank_jobs_resp.get_json()
    assert rj_data["ranking"]["total_jobs_compared"] >= 5

    rank_res_resp = client.post(
        "/api/rank-resumes",
        json={
            "job_title": "Python Backend Developer",
            "job_description": "Need Python, Flask, SQL, Docker, Git, Pytest, REST API.",
            "resumes": [
                {"sample_resume_id": "builtin_python_ml"},
                {"sample_resume_id": "builtin_fullstack"},
            ],
        },
    )
    assert rank_res_resp.status_code == 200
    rr_data = rank_res_resp.get_json()
    assert len(rr_data["ranked_resumes"]) == 2
    assert rr_data["ranked_resumes"][0]["overall_match_percentage"] >= rr_data["ranked_resumes"][1]["overall_match_percentage"]
