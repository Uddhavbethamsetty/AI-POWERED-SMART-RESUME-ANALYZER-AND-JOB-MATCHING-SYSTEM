"""Resume upload validation, PDF/DOCX text extraction, and candidate profile parser."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf as fitz  # PyMuPDF
from docx import Document
from werkzeug.utils import secure_filename

import config
from modules.nlp_processor import get_nlp_summary, preprocess_for_nlp
from modules.skill_extractor import extract_education, extract_experience, extract_skills


class ResumeParseError(ValueError):
    """Raised when an uploaded or selected resume file is invalid, empty, or corrupted."""


def allowed_file(filename: str) -> bool:
    """Return True if filename has an allowed extension (.pdf or .docx)."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract clean text from a PDF file using PyMuPDF (fitz)."""
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise ResumeParseError("The uploaded PDF file is empty or could not be found.")

    # Verify PDF magic header
    with path.open("rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise ResumeParseError("Invalid PDF file: file signature does not match PDF format.")

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ResumeParseError(f"Corrupted or unreadable PDF file: {exc}") from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ResumeParseError("The PDF file is password-protected and cannot be parsed.")
        pages: List[str] = []
        for page in doc:
            page_text = page.get_text("text") or ""
            if page_text.strip():
                pages.append(page_text)
        text = "\n".join(pages).strip()
    finally:
        doc.close()

    if len(text) < config.MIN_RESUME_TEXT_LENGTH:
        raise ResumeParseError(
            "No readable text could be extracted from the PDF (it may be empty or a scanned image)."
        )
    return text


def extract_text_from_docx(file_path: str | Path) -> str:
    """Extract clean text (paragraphs and tables) from a DOCX file using python-docx."""
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise ResumeParseError("The uploaded DOCX file is empty or could not be found.")

    # DOCX is a ZIP container starting with PK
    with path.open("rb") as f:
        header = f.read(2)
    if header != b"PK":
        raise ResumeParseError("Invalid DOCX file: file is not a valid Word (.docx) document.")

    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ResumeParseError(f"Corrupted or unreadable DOCX file: {exc}") from exc

    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())

    # Also extract text inside tables (common in modern resume templates)
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(dict.fromkeys(row_cells)))

    text = "\n".join(parts).strip()
    if len(text) < config.MIN_RESUME_TEXT_LENGTH:
        raise ResumeParseError("The DOCX file does not contain enough readable resume text.")
    return text


def extract_text_from_file(file_path: str | Path) -> str:
    """Dispatch extraction based on file extension (.pdf or .docx)."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext == ".docx":
        return extract_text_from_docx(path)
    raise ResumeParseError("Unsupported file format. Please upload a PDF or DOCX file.")


def save_and_extract_uploaded_file(file_storage, upload_dir: str | Path = config.UPLOAD_DIR) -> tuple[str, str]:
    """Validate, temporarily store safely, extract text, and clean up the uploaded file."""
    if file_storage is None or not file_storage.filename:
        raise ResumeParseError("No resume file was provided.")

    safe_name = secure_filename(file_storage.filename)
    if not safe_name or not allowed_file(safe_name):
        raise ResumeParseError("Invalid file format. Only .pdf and .docx resumes are supported.")

    upload_path = Path(upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)
    temp_path = upload_path / f"tmp_{os.getpid()}_{safe_name}"

    try:
        file_storage.save(str(temp_path))
        if temp_path.stat().st_size == 0:
            raise ResumeParseError("Uploaded file is empty (0 bytes).")
        if temp_path.stat().st_size > config.MAX_CONTENT_LENGTH:
            raise ResumeParseError("Uploaded file exceeds the 10 MB size limit.")
        extracted_text = extract_text_from_file(temp_path)
        return extracted_text, safe_name
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def extract_candidate_name(text: str) -> str:
    """Extract likely candidate name from the top lines of a resume."""
    if not text:
        return "Candidate"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    skip_words = {
        "resume", "curriculum", "vitae", "cv", "profile", "summary",
        "objective", "contact", "email", "phone", "address", "experience",
        "education", "skills", "projects", "linkedin", "github",
    }

    for line in lines[:8]:
        # Ignore lines containing emails, URLs, or mostly digits
        if "@" in line or "http" in line.lower() or "www." in line.lower():
            continue
        if sum(ch.isdigit() for ch in line) > 2:
            continue
        cleaned = re.sub(r"[^A-Za-z\s.'-]", " ", line).strip()
        words = [w for w in cleaned.split() if len(w) > 1]
        if 1 <= len(words) <= 4:
            if not any(w.lower() in skip_words for w in words):
                return " ".join(words).title()

    return "Candidate"


def extract_contact_info(text: str) -> Dict[str, Optional[str]]:
    """Extract email address, phone number, LinkedIn, and GitHub links."""
    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b|\+?\d{1,3}[\s.-]?\d{10}\b",
        text,
    )
    linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", text, re.IGNORECASE)
    github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?", text, re.IGNORECASE)

    return {
        "email": email_match.group(0) if email_match else None,
        "phone": phone_match.group(0).strip() if phone_match else None,
        "linkedin": linkedin_match.group(0) if linkedin_match else None,
        "github": github_match.group(0) if github_match else None,
    }


def parse_resume_text(raw_text: str, filename: str = "Resume") -> Dict[str, object]:
    """Parse raw resume text into structured candidate info, skills, NLP summary, and metadata."""
    if not raw_text or len(raw_text.strip()) < config.MIN_RESUME_TEXT_LENGTH:
        raise ResumeParseError("Resume content is too short or empty to analyze.")

    normalized_text = re.sub(r"\r\n?", "\n", raw_text).strip()
    name = extract_candidate_name(normalized_text)
    contact = extract_contact_info(normalized_text)
    skills_info = extract_skills(normalized_text)
    education = extract_education(normalized_text)
    experience = extract_experience(normalized_text)
    nlp_summary = get_nlp_summary(normalized_text)
    cleaned_nlp_text = preprocess_for_nlp(normalized_text)

    # Build human-readable resume analysis summary
    summary_parts = [
        f"Parsed {nlp_summary['raw_word_count']} words across {nlp_summary['sentence_count']} sentences.",
        f"Identified {skills_info['skill_count']} skills ({len(skills_info['technical_skills'])} technical).",
    ]
    if education:
        summary_parts.append(f"Detected education: {education[0]}.")
    else:
        summary_parts.append("No formal degree section explicitly detected.")

    if experience["years"]:
        summary_parts.append(f"Estimated ~{experience['years']} years experience ({experience['level']}).")
    else:
        summary_parts.append(f"Experience level assessed as {experience['level']}.")

    return {
        "filename": filename,
        "candidate_name": name,
        "email": contact["email"],
        "phone": contact["phone"],
        "linkedin": contact["linkedin"],
        "github": contact["github"],
        "education": education,
        "experience": experience,
        "skills": skills_info,
        "nlp_summary": nlp_summary,
        "cleaned_text": cleaned_nlp_text,
        "raw_text": normalized_text,
        "analysis_summary": " ".join(summary_parts),
    }
