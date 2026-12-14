"""Job matching module using Scikit-learn TF-IDF Vectorizer and Cosine Similarity."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from modules.nlp_processor import extract_keywords, preprocess_for_nlp
from modules.skill_extractor import extract_skills


class JobMatchError(ValueError):
    """Raised when job description input is empty or invalid."""


def _compute_tfidf_similarity_and_terms(
    resume_cleaned: str,
    jd_cleaned_list: List[str],
) -> tuple[List[float], List[List[str]]]:
    """Compute TF-IDF cosine similarity and top contributing shared terms for each JD."""
    if not resume_cleaned or not jd_cleaned_list:
        return [0.0] * len(jd_cleaned_list), [[] for _ in jd_cleaned_list]

    corpus = [resume_cleaned] + jd_cleaned_list
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    resume_vec = tfidf_matrix[0:1]
    jd_vecs = tfidf_matrix[1:]
    sims = cosine_similarity(resume_vec, jd_vecs).flatten()

    feature_names = np.array(vectorizer.get_feature_names_out())
    resume_arr = resume_vec.toarray().flatten()

    shared_terms_per_jd: List[List[str]] = []
    for idx in range(jd_vecs.shape[0]):
        jd_arr = jd_vecs[idx].toarray().flatten()
        contributions = resume_arr * jd_arr
        nonzero_indices = np.where(contributions > 0)[0]
        if len(nonzero_indices) == 0:
            shared_terms_per_jd.append([])
        else:
            sorted_idx = nonzero_indices[np.argsort(contributions[nonzero_indices])[::-1]]
            shared_terms_per_jd.append([str(feature_names[i]) for i in sorted_idx[:10]])

    return [float(s) for s in sims], shared_terms_per_jd


def _build_match_explanation(
    job_title: str,
    overall_pct: float,
    cosine_sim: float,
    matched_skills: List[str],
    missing_skills: List[str],
    shared_terms: List[str],
    predicted_category: Optional[str] = None,
) -> str:
    """Generate a clear human-readable explanation for why a job matches a resume."""
    if overall_pct >= 75:
        tier = "Strong match"
    elif overall_pct >= 50:
        tier = "Moderate match"
    elif overall_pct >= 25:
        tier = "Partial match"
    else:
        tier = "Low match"

    parts = [
        f"{tier} ({overall_pct:.1f}%) for {job_title} with raw TF-IDF cosine similarity of {cosine_sim:.3f}."
    ]
    if matched_skills:
        top_matched = ", ".join(matched_skills[:6])
        parts.append(f"Candidate matches {len(matched_skills)} required skill(s) including {top_matched}.")
    else:
        parts.append("No direct overlap was found with the extracted required job skills.")

    if shared_terms:
        parts.append(f"Key overlapping TF-IDF terms: {', '.join(shared_terms[:5])}.")

    if missing_skills:
        parts.append(f"Primary skill gaps to address: {', '.join(missing_skills[:5])}.")
    else:
        parts.append("All identified job skills are present in the resume.")

    if predicted_category and predicted_category != "UNKNOWN":
        parts.append(f"Predicted resume profile category: {predicted_category}.")

    return " ".join(parts)


def match_resume_to_job(
    resume_data: Dict[str, object],
    job_title: str,
    job_description: str,
    job_id: Optional[str] = None,
    predicted_category: Optional[str] = None,
) -> Dict[str, object]:
    """Compare one parsed resume against a single job description."""
    if not job_description or len(job_description.strip()) < config.MIN_JOB_DESCRIPTION_LENGTH:
        raise JobMatchError(
            f"Job description for '{job_title}' is empty or too short (minimum {config.MIN_JOB_DESCRIPTION_LENGTH} characters)."
        )

    resume_raw = str(resume_data.get("raw_text", ""))
    resume_cleaned = str(resume_data.get("cleaned_text") or preprocess_for_nlp(resume_raw))
    resume_skills = set(resume_data.get("skills", {}).get("all_skills", []))
    if not resume_skills and resume_raw:
        resume_skills = set(extract_skills(resume_raw)["all_skills"])

    jd_cleaned = preprocess_for_nlp(job_description)
    if not jd_cleaned:
        raise JobMatchError("Job description contains no meaningful searchable words after preprocessing.")

    jd_skills_info = extract_skills(job_description)
    jd_skills = set(jd_skills_info["all_skills"])
    jd_keywords = extract_keywords(job_description, top_n=15)

    sims, shared_terms_list = _compute_tfidf_similarity_and_terms(resume_cleaned, [jd_cleaned])
    cosine_sim = sims[0]
    shared_terms = shared_terms_list[0]

    matched_skills = sorted(resume_skills & jd_skills)
    missing_skills = sorted(jd_skills - resume_skills)
    extra_skills = sorted(resume_skills - jd_skills)

    if jd_skills:
        skill_match_pct = (len(matched_skills) / len(jd_skills)) * 100.0
        # Calibrated TF-IDF component capped at 100% combined with direct skill coverage
        scaled_tfidf_pct = min(100.0, cosine_sim * 180.0)
        overall_pct = (0.45 * scaled_tfidf_pct) + (0.55 * skill_match_pct)
    else:
        # Fallback if a non-technical JD has no taxonomy skills
        skill_match_pct = min(100.0, cosine_sim * 100.0)
        overall_pct = min(100.0, cosine_sim * 160.0)

    overall_pct = round(max(0.0, min(100.0, overall_pct)), 2)
    tfidf_pct = round(cosine_sim * 100.0, 2)
    skill_match_pct = round(skill_match_pct, 2)

    explanation = _build_match_explanation(
        job_title=job_title or "Target Role",
        overall_pct=overall_pct,
        cosine_sim=cosine_sim,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        shared_terms=shared_terms,
        predicted_category=predicted_category,
    )

    return {
        "job_id": job_id or "custom",
        "job_title": job_title or "Custom Job Description",
        "overall_match_percentage": overall_pct,
        "tfidf_cosine_similarity": round(cosine_sim, 4),
        "tfidf_similarity_percentage": tfidf_pct,
        "skill_match_percentage": skill_match_pct,
        "required_skills": sorted(jd_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_candidate_skills": extra_skills[:15],
        "jd_keywords": jd_keywords,
        "shared_tfidf_terms": shared_terms,
        "explanation": explanation,
    }


def rank_jobs_for_resume(
    resume_data: Dict[str, object],
    jobs: List[Dict[str, str]],
    predicted_category: Optional[str] = None,
) -> Dict[str, object]:
    """Compare one resume against multiple job descriptions and rank them best-to-worst."""
    if not jobs:
        raise JobMatchError("At least one job description is required for ranking.")

    valid_jobs = [
        j for j in jobs
        if j.get("description") and len(str(j["description"]).strip()) >= config.MIN_JOB_DESCRIPTION_LENGTH
    ]
    if not valid_jobs:
        raise JobMatchError("None of the provided job descriptions contain enough text to compare.")

    resume_raw = str(resume_data.get("raw_text", ""))
    resume_cleaned = str(resume_data.get("cleaned_text") or preprocess_for_nlp(resume_raw))
    resume_skills = set(resume_data.get("skills", {}).get("all_skills", []))
    if not resume_skills and resume_raw:
        resume_skills = set(extract_skills(resume_raw)["all_skills"])

    jd_cleaned_list = [preprocess_for_nlp(str(j["description"])) for j in valid_jobs]
    sims, shared_terms_list = _compute_tfidf_similarity_and_terms(resume_cleaned, jd_cleaned_list)

    ranked_results: List[Dict[str, object]] = []
    for idx, job in enumerate(valid_jobs):
        title = str(job.get("title") or f"Job {idx + 1}")
        desc = str(job["description"])
        job_id = str(job.get("id") or f"job_{idx + 1}")

        jd_skills = set(extract_skills(desc)["all_skills"])
        matched_skills = sorted(resume_skills & jd_skills)
        missing_skills = sorted(jd_skills - resume_skills)
        cosine_sim = sims[idx]
        shared_terms = shared_terms_list[idx]

        if jd_skills:
            skill_match_pct = (len(matched_skills) / len(jd_skills)) * 100.0
            scaled_tfidf_pct = min(100.0, cosine_sim * 180.0)
            overall_pct = (0.45 * scaled_tfidf_pct) + (0.55 * skill_match_pct)
        else:
            skill_match_pct = min(100.0, cosine_sim * 100.0)
            overall_pct = min(100.0, cosine_sim * 160.0)

        overall_pct = round(max(0.0, min(100.0, overall_pct)), 2)
        explanation = _build_match_explanation(
            job_title=title,
            overall_pct=overall_pct,
            cosine_sim=cosine_sim,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            shared_terms=shared_terms,
            predicted_category=predicted_category,
        )

        ranked_results.append(
            {
                "job_id": job_id,
                "job_title": title,
                "overall_match_percentage": overall_pct,
                "tfidf_cosine_similarity": round(cosine_sim, 4),
                "tfidf_similarity_percentage": round(cosine_sim * 100.0, 2),
                "skill_match_percentage": round(skill_match_pct, 2),
                "required_skills": sorted(jd_skills),
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "shared_tfidf_terms": shared_terms,
                "explanation": explanation,
            }
        )

    ranked_results.sort(
        key=lambda item: (item["overall_match_percentage"], item["tfidf_cosine_similarity"]),
        reverse=True,
    )
    for rank, item in enumerate(ranked_results, start=1):
        item["rank"] = rank

    return {
        "total_jobs_compared": len(ranked_results),
        "best_match": ranked_results[0],
        "ranked_jobs": ranked_results,
    }


def rank_resumes_for_job(
    resumes: List[Dict[str, object]],
    job_title: str,
    job_description: str,
) -> List[Dict[str, object]]:
    """Compare multiple parsed resumes against a single job description and rank candidates."""
    if not resumes:
        return []
    results = []
    for idx, res in enumerate(resumes):
        match = match_resume_to_job(res, job_title=job_title, job_description=job_description)
        results.append(
            {
                "candidate_name": res.get("candidate_name", f"Candidate {idx + 1}"),
                "filename": res.get("filename", f"resume_{idx + 1}"),
                "overall_match_percentage": match["overall_match_percentage"],
                "tfidf_cosine_similarity": match["tfidf_cosine_similarity"],
                "skill_match_percentage": match["skill_match_percentage"],
                "matched_skills": match["matched_skills"],
                "missing_skills": match["missing_skills"],
                "explanation": match["explanation"],
            }
        )
    results.sort(
        key=lambda item: (item["overall_match_percentage"], item["tfidf_cosine_similarity"]),
        reverse=True,
    )
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    return results
