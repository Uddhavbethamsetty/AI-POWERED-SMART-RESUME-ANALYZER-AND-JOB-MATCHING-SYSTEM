"""Skill gap analysis and personalized profile improvement recommendation engine."""

from __future__ import annotations

from typing import Dict, List

from modules.skill_extractor import SKILL_TO_CATEGORY

# Related skill recommendations: if a JD asks for X or candidate has X, suggest complementary skills
COMPLEMENTARY_SKILLS: Dict[str, List[str]] = {
    "Python": ["Pytest", "FastAPI", "Docker", "Git"],
    "Flask": ["REST API", "SQLite", "PostgreSQL", "Docker", "Pytest"],
    "Django": ["PostgreSQL", "REST API", "Redis", "Docker"],
    "Machine Learning": ["Scikit-learn", "Pandas", "NumPy", "Feature Engineering", "Statistics"],
    "Scikit-learn": ["Pandas", "NumPy", "TF-IDF", "Data Visualization"],
    "NLP": ["NLTK", "spaCy", "TF-IDF", "Hugging Face"],
    "Deep Learning": ["PyTorch", "TensorFlow", "Computer Vision"],
    "Data Analysis": ["SQL", "Pandas", "Power BI", "Tableau", "Microsoft Excel"],
    "React": ["TypeScript", "Next.js", "Redux", "Tailwind CSS", "REST API"],
    "JavaScript": ["TypeScript", "React", "Node.js", "HTML5", "CSS3"],
    "Node.js": ["Express.js", "MongoDB", "PostgreSQL", "REST API", "Docker"],
    "AWS": ["Docker", "Kubernetes", "Terraform", "CI/CD", "Linux"],
    "Docker": ["Kubernetes", "CI/CD", "Linux", "GitHub Actions"],
    "SQL": ["PostgreSQL", "MySQL", "Data Analysis"],
    "Java": ["Spring Boot", "SQL", "Microservices", "REST API"],
    "Financial Analysis": ["Microsoft Excel", "Accounting", "Power BI", "SQL"],
    "Accounting": ["Microsoft Excel", "QuickBooks", "Auditing", "Taxation"],
    "UI/UX Design": ["Figma", "Wireframing", "Responsive Design", "HTML5", "CSS3"],
}


def generate_skill_gap_and_recommendations(
    resume_data: Dict[str, object],
    match_result: Dict[str, object],
    predicted_category: str = "UNKNOWN",
) -> Dict[str, object]:
    """Generate skill gap breakdown, recommended skills, and profile improvement tips."""
    candidate_skills = set(resume_data.get("skills", {}).get("all_skills", []))
    matched_skills: List[str] = list(match_result.get("matched_skills", []))
    missing_skills: List[str] = list(match_result.get("missing_skills", []))
    required_skills: List[str] = list(match_result.get("required_skills", []))

    # Recommend complementary skills not already in candidate_skills or missing_skills
    recommended_pool: List[str] = []
    seen_rec = set(candidate_skills) | set(missing_skills)

    for skill in missing_skills + matched_skills:
        for comp in COMPLEMENTARY_SKILLS.get(skill, []):
            if comp not in seen_rec:
                seen_rec.add(comp)
                recommended_pool.append(comp)

    # Keep concise, high-value list of recommended skills
    recommended_skills = recommended_pool[:8]

    # Profile completeness & quality audit
    completeness_checks = {
        "has_email": bool(resume_data.get("email")),
        "has_phone": bool(resume_data.get("phone")),
        "has_links": bool(resume_data.get("linkedin") or resume_data.get("github")),
        "has_education": bool(resume_data.get("education")),
        "has_experience": bool(
            resume_data.get("experience", {}).get("has_experience_section")
            or (resume_data.get("experience", {}).get("years", 0) or 0) > 0
        ),
        "has_sufficient_skills": len(candidate_skills) >= 5,
    }

    passed_checks = sum(1 for v in completeness_checks.values() if v)
    completeness_score = round((passed_checks / len(completeness_checks)) * 100, 1)

    # Strengths & Areas for improvement
    strengths: List[str] = []
    areas_for_improvement: List[str] = []
    resume_tips: List[str] = []

    if matched_skills:
        strengths.append(
            f"Strong alignment on {len(matched_skills)} core job skill(s): {', '.join(matched_skills[:6])}."
        )
    if len(candidate_skills) >= 8:
        strengths.append(f"Broad skill coverage with {len(candidate_skills)} verified skills identified.")
    if completeness_checks["has_education"]:
        strengths.append(f"Clear educational background ({resume_data['education'][0]}).")
    if completeness_checks["has_experience"]:
        exp = resume_data.get("experience", {})
        strengths.append(f"Relevant work/project experience ({exp.get('level', 'Detected')}).")
    if not strengths:
        strengths.append("Resume text was successfully parsed and processed by the NLP pipeline.")

    if missing_skills:
        areas_for_improvement.append(
            f"Learn or highlight {len(missing_skills)} missing required skill(s): {', '.join(missing_skills[:6])}."
        )
        resume_tips.append(
            f"Add hands-on projects or certifications demonstrating {', '.join(missing_skills[:4])} if you have exposure to them."
        )
    else:
        areas_for_improvement.append("No critical skill gaps detected for the selected job requirements.")

    if not completeness_checks["has_email"] or not completeness_checks["has_phone"]:
        areas_for_improvement.append("Contact details (email or phone number) are incomplete or missing.")
        resume_tips.append("Place a clear header with email address and phone number at the top of your resume.")

    if not completeness_checks["has_links"]:
        areas_for_improvement.append("No LinkedIn or GitHub profile URL detected.")
        resume_tips.append("Include clickable LinkedIn and GitHub/portfolio links to boost recruiter verification.")

    if not completeness_checks["has_education"]:
        areas_for_improvement.append("Education qualifications could not be clearly detected.")
        resume_tips.append("Add a dedicated Education section listing degree, institution, and graduation year.")

    if not completeness_checks["has_experience"]:
        areas_for_improvement.append("Work experience or duration indicators are missing.")
        resume_tips.append("Include internships, projects, or roles with clear date ranges (e.g., 2023 - 2025) and measurable impact.")

    word_count = resume_data.get("nlp_summary", {}).get("raw_word_count", 0)
    if word_count < 180:
        resume_tips.append("Expand project bullet points with action verbs and quantified outcomes (e.g., 'Improved accuracy by 15%').")
    elif word_count > 1200:
        resume_tips.append("Consider tightening verbose sections so key technical skills stand out within 1-2 pages.")
    else:
        resume_tips.append("Tailor your top summary and skills section with job-specific keywords before submitting.")

    # Group missing skills by domain category for chart/UI clarity
    missing_by_category: Dict[str, List[str]] = {}
    for sk in missing_skills:
        cat = SKILL_TO_CATEGORY.get(sk, "Other")
        missing_by_category.setdefault(cat, []).append(sk)

    matched_by_category: Dict[str, List[str]] = {}
    for sk in matched_skills:
        cat = SKILL_TO_CATEGORY.get(sk, "Other")
        matched_by_category.setdefault(cat, []).append(sk)

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "recommended_skills": recommended_skills,
        "required_skill_count": len(required_skills),
        "matched_skill_count": len(matched_skills),
        "missing_skill_count": len(missing_skills),
        "recommended_skill_count": len(recommended_skills),
        "completeness_score": completeness_score,
        "completeness_checks": completeness_checks,
        "strengths": strengths,
        "areas_for_improvement": areas_for_improvement,
        "resume_improvement_tips": resume_tips,
        "missing_by_category": missing_by_category,
        "matched_by_category": matched_by_category,
        "predicted_category": predicted_category,
    }
