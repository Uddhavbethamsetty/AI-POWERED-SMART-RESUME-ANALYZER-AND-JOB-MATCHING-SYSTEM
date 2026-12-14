"""Skill, education, and work-experience extraction module."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Categorized canonical skills -> list of aliases / search variants
SKILL_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "Programming Languages": {
        "Python": ["python"],
        "Java": ["java"],
        "JavaScript": ["javascript", "js"],
        "TypeScript": ["typescript", "ts"],
        "C++": ["c++", "cpp"],
        "C#": ["c#", "csharp"],
        "C": ["c programming", "c language", "c/c++"],
        "Go": ["golang"],
        "Rust": ["rust"],
        "PHP": ["php"],
        "Ruby": ["ruby"],
        "Swift": ["swift"],
        "Kotlin": ["kotlin"],
        "Scala": ["scala"],
        "R": ["r programming", "r language", "rstudio", "r/python", "python/r"],
        "MATLAB": ["matlab"],
        "Bash / Shell": ["bash", "shell scripting", "shell script"],
    },
    "Web & Frontend": {
        "HTML5": ["html5", "html"],
        "CSS3": ["css3", "css"],
        "Bootstrap": ["bootstrap"],
        "Tailwind CSS": ["tailwind", "tailwind css"],
        "React": ["react", "react.js", "reactjs"],
        "Next.js": ["next.js", "nextjs"],
        "Angular": ["angular", "angularjs"],
        "Vue.js": ["vue", "vue.js", "vuejs"],
        "jQuery": ["jquery"],
        "Redux": ["redux"],
        "Chart.js": ["chart.js", "chartjs"],
        "Responsive Design": ["responsive design", "responsive web design"],
    },
    "Backend & APIs": {
        "Flask": ["flask"],
        "Django": ["django"],
        "FastAPI": ["fastapi"],
        "Node.js": ["node.js", "nodejs"],
        "Express.js": ["express", "express.js", "expressjs"],
        "Spring Boot": ["spring boot", "spring framework"],
        ".NET": [".net", "asp.net", "dotnet"],
        "REST API": ["rest api", "restful api", "rest apis", "restful"],
        "GraphQL": ["graphql"],
        "Microservices": ["microservices", "microservice"],
        "WebSockets": ["websockets", "websocket"],
    },
    "Data Science & AI/ML": {
        "Machine Learning": ["machine learning", "ml"],
        "Deep Learning": ["deep learning", "dl"],
        "NLP": ["nlp", "natural language processing"],
        "Computer Vision": ["computer vision"],
        "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "SciPy": ["scipy"],
        "NLTK": ["nltk"],
        "spaCy": ["spacy"],
        "TensorFlow": ["tensorflow"],
        "PyTorch": ["pytorch"],
        "Keras": ["keras"],
        "XGBoost": ["xgboost"],
        "Hugging Face": ["hugging face", "huggingface", "transformers"],
        "OpenCV": ["opencv"],
        "TF-IDF": ["tf-idf", "tfidf"],
        "Feature Engineering": ["feature engineering"],
        "Data Science": ["data science"],
        "Data Analysis": ["data analysis", "data analytics"],
        "Data Visualization": ["data visualization"],
        "Matplotlib": ["matplotlib"],
        "Seaborn": ["seaborn"],
        "Power BI": ["power bi", "powerbi"],
        "Tableau": ["tableau"],
        "Statistics": ["statistics", "statistical analysis"],
    },
    "Databases": {
        "SQL": ["sql"],
        "MySQL": ["mysql"],
        "PostgreSQL": ["postgresql", "postgres"],
        "SQLite": ["sqlite"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "Oracle": ["oracle db", "oracle sql", "oracle"],
        "SQL Server": ["sql server", "mssql", "t-sql"],
        "Firebase": ["firebase"],
        "Elasticsearch": ["elasticsearch"],
    },
    "Cloud & DevOps": {
        "AWS": ["aws", "amazon web services"],
        "Azure": ["azure", "microsoft azure"],
        "Google Cloud (GCP)": ["gcp", "google cloud", "google cloud platform"],
        "Docker": ["docker"],
        "Kubernetes": ["kubernetes", "k8s"],
        "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment"],
        "Jenkins": ["jenkins"],
        "GitHub Actions": ["github actions"],
        "Terraform": ["terraform"],
        "Linux": ["linux", "ubuntu"],
        "Nginx": ["nginx"],
        "Apache": ["apache"],
    },
    "Tools & Testing": {
        "Git": ["git"],
        "GitHub": ["github"],
        "GitLab": ["gitlab"],
        "Pytest": ["pytest"],
        "Unit Testing": ["unit testing", "unittest"],
        "Selenium": ["selenium"],
        "Postman": ["postman"],
        "Jira": ["jira"],
        "VS Code": ["vs code", "vscode", "visual studio code"],
        "Jupyter": ["jupyter", "jupyter notebook"],
        "PyMuPDF": ["pymupdf", "fitz"],
    },
    "Cybersecurity & Networking": {
        "Network Security": ["network security"],
        "Penetration Testing": ["penetration testing", "pentesting"],
        "OWASP": ["owasp"],
        "SIEM": ["siem"],
        "Firewalls": ["firewall", "firewalls"],
        "Cryptography": ["cryptography", "encryption"],
        "TCP/IP": ["tcp/ip"],
    },
    "Business, Finance & Management": {
        "Microsoft Excel": ["ms excel", "microsoft excel", "excel"],
        "Financial Analysis": ["financial analysis", "financial modeling", "financial reporting"],
        "Accounting": ["accounting", "gaap", "bookkeeping", "accounts payable", "accounts receivable"],
        "Auditing": ["auditing", "internal audit"],
        "Taxation": ["taxation", "tax preparation"],
        "QuickBooks": ["quickbooks"],
        "SAP": ["sap"],
        "CRM": ["crm", "salesforce"],
        "Project Management": ["project management"],
        "Agile / Scrum": ["agile", "scrum", "kanban"],
        "Business Analysis": ["business analysis", "requirements gathering"],
        "Human Resources": ["recruitment", "talent acquisition", "onboarding", "payroll", "hris"],
        "Digital Marketing": ["seo", "sem", "google analytics", "social media marketing", "content marketing"],
        "Sales & Negotiation": ["lead generation", "cold calling", "b2b sales", "account management"],
    },
    "Design & Media": {
        "UI/UX Design": ["ui/ux", "ux design", "ui design", "user experience", "user interface"],
        "Figma": ["figma"],
        "Adobe Photoshop": ["photoshop", "adobe photoshop"],
        "Adobe Illustrator": ["illustrator", "adobe illustrator"],
        "Canva": ["canva"],
        "Wireframing": ["wireframing", "prototyping"],
    },
    "Professional & Soft Skills": {
        "Communication": ["communication", "verbal communication", "written communication"],
        "Leadership": ["leadership", "team leadership"],
        "Problem Solving": ["problem solving", "problem-solving", "analytical skills"],
        "Teamwork": ["teamwork", "collaboration", "cross-functional"],
        "Time Management": ["time management"],
        "Critical Thinking": ["critical thinking"],
        "Presentation": ["presentation skills", "public speaking"],
    },
}

# Precompile exact regex patterns for fast, accurate skill extraction
_COMPILED_PATTERNS: List[Tuple[str, str, re.Pattern[str]]] = []

for _cat, _skills in SKILL_TAXONOMY.items():
    for _canonical, _aliases in _skills.items():
        for _alias in _aliases:
            escaped = re.escape(_alias)
            # Handle tokens with non-word characters like c++, c#, .net, ci/cd
            if re.search(r"[^a-zA-Z0-9\s]", _alias):
                pattern = re.compile(r"(?<![a-zA-Z0-9])" + escaped + r"(?![a-zA-Z0-9])", re.IGNORECASE)
            else:
                pattern = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)
            _COMPILED_PATTERNS.append((_cat, _canonical, pattern))

# Extra case-sensitive patterns for single-letter languages (C, R, Go)
_SINGLE_LETTER_PATTERNS: List[Tuple[str, str, re.Pattern[str]]] = [
    (
        "Programming Languages",
        "C",
        re.compile(r"(?<![A-Za-z0-9./-])C(?![A-Za-z0-9+#.-]|ategory|ontact|ompany|ertificate|urriculum)"),
    ),
    (
        "Programming Languages",
        "R",
        re.compile(r"(?<![A-Za-z0-9./-])R(?=(?:\s*[,/|&]\s*(?:Python|SQL|SAS|Tableau|Java))|(?:\s+Studio))"),
    ),
    (
        "Programming Languages",
        "Go",
        re.compile(r"(?<![A-Za-z0-9./-])Go(?=\s*[,/|]|\s+(?:programming|developer|engineer|backend))"),
    ),
]

# Build flat lookup of canonical skill -> category
SKILL_TO_CATEGORY: Dict[str, str] = {
    canonical: cat
    for cat, skills in SKILL_TAXONOMY.items()
    for canonical in skills
}


def extract_skills(text: str) -> Dict[str, object]:
    """Extract canonical technical and professional skills grouped by category."""
    if not text or not isinstance(text, str):
        return {
            "all_skills": [],
            "technical_skills": [],
            "soft_skills": [],
            "categorized_skills": {},
            "skill_count": 0,
        }

    found_by_cat: Dict[str, set[str]] = {}

    for cat, canonical, pattern in _COMPILED_PATTERNS:
        if pattern.search(text):
            found_by_cat.setdefault(cat, set()).add(canonical)

    # Check single-letter programming languages safely
    for cat, canonical, pattern in _SINGLE_LETTER_PATTERNS:
        if pattern.search(text):
            found_by_cat.setdefault(cat, set()).add(canonical)

    categorized = {
        cat: sorted(skills)
        for cat, skills in found_by_cat.items()
        if skills
    }

    all_skills = sorted({skill for skills in categorized.values() for skill in skills})
    soft_skills = categorized.get("Professional & Soft Skills", [])
    technical_skills = sorted([s for s in all_skills if s not in soft_skills])

    return {
        "all_skills": all_skills,
        "technical_skills": technical_skills,
        "soft_skills": soft_skills,
        "categorized_skills": categorized,
        "skill_count": len(all_skills),
    }


def extract_education(text: str) -> List[str]:
    """Extract education qualifications and degree lines from resume text."""
    if not text:
        return []

    degree_patterns = [
        r"\b(?:Ph\.?D\.?|Doctor of Philosophy)\b[^\n.;]*",
        r"\b(?:M\.?Tech|M\.?E\.?|M\.?S\.?|M\.?Sc\.?|MBA|MCA|Master(?:'s)?\s+(?:of|in)\s+[A-Za-z\s&,/]+)\b[^\n.;]*",
        r"\b(?:B\.?Tech|B\.?E\.?|B\.?Sc\.?|BCA|B\.?Com|B\.?A\.?|Bachelor(?:'s)?\s+(?:of|in)\s+[A-Za-z\s&,/]+)\b[^\n.;]*",
        r"\b(?:Associate\s+Degree|Diploma\s+in\s+[A-Za-z\s&,/]+|High\s+School\s+Diploma)\b[^\n.;]*",
    ]

    matches: List[str] = []
    seen_lower: set[str] = set()

    for pat in degree_patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            snippet = re.sub(r"\s+", " ", m.group(0)).strip(" ,;:-")
            if 3 <= len(snippet) <= 140:
                key = snippet.lower()
                if key not in seen_lower:
                    seen_lower.add(key)
                    matches.append(snippet)

    # Also check lines under Education section if no direct degree pattern was found
    if not matches:
        edu_section = re.search(
            r"(?is)(?:education|academic background|qualifications)\s*[:\n]+(.{10,350})",
            text,
        )
        if edu_section:
            lines = [ln.strip() for ln in edu_section.group(1).splitlines() if len(ln.strip()) > 4]
            for ln in lines[:3]:
                matches.append(ln[:120])

    return matches[:6]


def extract_experience(text: str) -> Dict[str, object]:
    """Estimate years of experience, seniority level, and experience highlights."""
    if not text:
        return {
            "years": 0.0,
            "level": "Not Specified",
            "highlights": [],
            "has_experience_section": False,
        }

    # Direct mentions like "3+ years of experience", "5 years experience"
    year_mentions = [
        float(m.group(1))
        for m in re.finditer(r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*years?\s+(?:of\s+)?(?:experience|exp)\b", text, re.IGNORECASE)
    ]

    # Date ranges like "2020 - 2024" or "2021 - Present"
    date_ranges = re.findall(
        r"\b(19\d{2}|20[0-2]\d)\s*(?:-|–|to)\s*(19\d{2}|20[0-2]\d|present|current)\b",
        text,
        re.IGNORECASE,
    )
    computed_span = 0.0
    if date_ranges:
        starts = []
        ends = []
        for start_str, end_str in date_ranges:
            start_yr = int(start_str)
            end_yr = 2026 if end_str.lower() in {"present", "current"} else int(end_str)
            if 1980 <= start_yr <= end_yr <= 2026:
                starts.append(start_yr)
                ends.append(end_yr)
        if starts and ends:
            computed_span = float(max(ends) - min(starts))

    years = max(year_mentions) if year_mentions else computed_span
    years = min(years, 40.0)

    has_exp_section = bool(
        re.search(r"(?im)^\s*(?:work\s+experience|professional\s+experience|experience|employment\s+history)\b", text)
    )

    if years >= 5:
        level = "Senior (5+ yrs)"
    elif years >= 3:
        level = "Mid-Level (3-5 yrs)"
    elif years >= 1:
        level = "Junior (1-2 yrs)"
    elif has_exp_section or re.search(r"\b(intern|internship|fresher|entry[- ]level|project)\b", text, re.IGNORECASE):
        level = "Entry-Level / Intern"
    else:
        level = "Not Specified"

    # Extract concise experience role/title lines
    highlights: List[str] = []
    exp_match = re.search(
        r"(?is)(?:work\s+experience|professional\s+experience|experience|employment\s+history)\s*[:\n]+(.{20,800})",
        text,
    )
    if exp_match:
        raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in exp_match.group(1).splitlines()]
        for ln in raw_lines:
            if 12 <= len(ln) <= 130 and not re.match(r"^(?:education|skills|projects|certifications)\b", ln, re.I):
                highlights.append(ln)
            if len(highlights) >= 5:
                break

    return {
        "years": round(years, 1),
        "level": level,
        "highlights": highlights,
        "has_experience_section": has_exp_section,
    }
