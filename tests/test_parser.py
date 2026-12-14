"""Tests for resume parsing (PDF, DOCX, dataset PDFs, invalid/corrupted files, candidate info)."""

from pathlib import Path

import pymupdf as fitz
import pytest
from docx import Document

import config
from modules.resume_parser import (
    ResumeParseError,
    extract_text_from_docx,
    extract_text_from_file,
    extract_text_from_pdf,
    parse_resume_text,
)


def _create_sample_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def _create_sample_docx(path: Path, lines: list[str]) -> Path:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    doc.save(str(path))
    return path


def test_parse_valid_pdf_and_candidate_info(tmp_path):
    pdf_path = _create_sample_pdf(
        tmp_path / "candidate.pdf",
        (
            "Rahul Verma\n"
            "rahul.verma@example.com | +91 9876543210\n"
            "B.Tech in Computer Science\n"
            "3+ years of experience in Python, Flask, SQL, Docker, Git.\n"
        ),
    )
    text = extract_text_from_pdf(pdf_path)
    parsed = parse_resume_text(text, filename="candidate.pdf")

    assert parsed["candidate_name"] == "Rahul Verma"
    assert parsed["email"] == "rahul.verma@example.com"
    assert "9876543210" in (parsed["phone"] or "")
    assert len(parsed["education"]) >= 1
    assert parsed["experience"]["years"] == 3.0
    assert "Python" in parsed["skills"]["all_skills"]
    assert "Flask" in parsed["skills"]["all_skills"]


def test_parse_valid_docx(tmp_path):
    docx_path = _create_sample_docx(
        tmp_path / "resume.docx",
        [
            "Sneha Kulkarni",
            "Email: sneha.k@example.com | Phone: (415) 555-0142",
            "Education: M.Sc. in Data Science",
            "Skills: Python, Scikit-learn, Pandas, NumPy, NLP, SQL, Power BI",
            "Work Experience: Data Scientist (2022 - 2025)",
        ],
    )
    text = extract_text_from_docx(docx_path)
    parsed = parse_resume_text(text, filename="resume.docx")

    assert parsed["candidate_name"] == "Sneha Kulkarni"
    assert parsed["email"] == "sneha.k@example.com"
    assert "Scikit-learn" in parsed["skills"]["all_skills"]
    assert "Pandas" in parsed["skills"]["all_skills"]


def test_parse_real_kaggle_dataset_pdf():
    it_dir = config.DATASET_PDF_DIR / "INFORMATION-TECHNOLOGY"
    pdfs = sorted(it_dir.glob("*.pdf"))
    assert len(pdfs) > 0, "Expected Kaggle dataset IT PDFs to be present"

    text = extract_text_from_pdf(pdfs[0])
    parsed = parse_resume_text(text, filename=pdfs[0].name)
    assert len(parsed["raw_text"]) > 100
    assert parsed["nlp_summary"]["raw_word_count"] > 20


def test_invalid_and_corrupted_files(tmp_path):
    # Corrupted PDF with invalid signature
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT_A_PDF_HEADER_GARBAGE")
    with pytest.raises(ResumeParseError):
        extract_text_from_pdf(bad_pdf)

    # Valid PDF header but corrupted body
    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"%PDF-1.4\ncorrupted_stream_bytes")
    with pytest.raises(ResumeParseError):
        extract_text_from_pdf(broken_pdf)

    # Empty DOCX
    empty_docx = tmp_path / "empty.docx"
    empty_docx.write_bytes(b"")
    with pytest.raises(ResumeParseError):
        extract_text_from_docx(empty_docx)

    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Some plain text file", encoding="utf-8")
    with pytest.raises(ResumeParseError):
        extract_text_from_file(txt_file)


def test_resume_missing_education_and_experience():
    raw = (
        "Alex Carter\n"
        "alex@example.com\n"
        "Skills: Python, HTML5, CSS3, JavaScript, Git, Docker, Linux\n"
    )
    parsed = parse_resume_text(raw, filename="minimal.pdf")
    assert parsed["education"] == []
    assert parsed["experience"]["years"] == 0.0
    assert parsed["experience"]["level"] == "Not Specified"
    assert "Python" in parsed["skills"]["all_skills"]
