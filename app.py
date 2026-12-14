"""Flask web application and REST API for AI-Powered Smart Resume Analyzer and Job Matching System."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

import config
from data.sample_jobs import SAMPLE_JOBS
from modules.job_matcher import (
    JobMatchError,
    match_resume_to_job,
    rank_jobs_for_resume,
    rank_resumes_for_job,
)
from modules.recommendation_engine import generate_skill_gap_and_recommendations
from modules.resume_classifier import get_model_metrics, predict_resume_category
from modules.resume_parser import (
    ResumeParseError,
    parse_resume_text,
    save_and_extract_uploaded_file,
)
from modules.sample_provider import list_sample_resumes, load_sample_resume_text


def create_app() -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Uploaded file exceeds the maximum allowed size of 10 MB.",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "API endpoint not found."}), 404
        return render_template("index.html"), 404

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "success": True,
                "status": "healthy",
                "model_available": config.CLASSIFIER_PATH.exists() and config.VECTORIZER_PATH.exists(),
                "dataset_available": config.DATASET_CSV_PATH.exists(),
            }
        )

    @app.route("/api/samples", methods=["GET"])
    def get_samples():
        return jsonify(
            {
                "success": True,
                "sample_jobs": SAMPLE_JOBS,
                "sample_resumes": list_sample_resumes(),
            }
        )

    @app.route("/api/model-metrics", methods=["GET"])
    def model_metrics():
        metrics = get_model_metrics()
        if not metrics:
            return jsonify(
                {
                    "success": False,
                    "error": "Model evaluation metrics not found. Run train_model.py first.",
                }
            ), 404
        return jsonify({"success": True, "metrics": metrics})

    def _resolve_resume_input() -> tuple[str, str]:
        """Extract raw resume text and filename from upload, sample_id, or direct text."""
        if "resume_file" in request.files and request.files["resume_file"].filename:
            return save_and_extract_uploaded_file(request.files["resume_file"])

        payload = request.get_json(silent=True) if request.is_json else request.form
        payload = payload or {}

        sample_id = str(payload.get("sample_resume_id") or "").strip()
        if sample_id:
            return load_sample_resume_text(sample_id)

        raw_text = str(payload.get("resume_text") or "").strip()
        filename = str(payload.get("filename") or "Pasted_Resume.txt").strip()
        if raw_text:
            return raw_text, filename

        raise ResumeParseError("Please upload a PDF/DOCX resume or choose a sample resume.")

    @app.route("/api/analyze", methods=["POST"])
    def analyze_resume():
        try:
            raw_text, filename = _resolve_resume_input()
            parsed = parse_resume_text(raw_text, filename=filename)

            try:
                classification = predict_resume_category(parsed["raw_text"])
            except FileNotFoundError:
                classification = {
                    "predicted_category": "MODEL_NOT_TRAINED",
                    "confidence": 0.0,
                    "top_predictions": [],
                }

            payload = request.get_json(silent=True) if request.is_json else request.form
            payload = payload or {}
            job_title = str(payload.get("job_title") or "").strip() or "Target Job Role"
            job_description = str(payload.get("job_description") or "").strip()
            compare_all = str(payload.get("compare_all_jobs") or "true").lower() in {"1", "true", "yes"}

            job_match = None
            recommendations = None
            ranked_jobs = None

            if job_description:
                job_match = match_resume_to_job(
                    parsed,
                    job_title=job_title,
                    job_description=job_description,
                    predicted_category=str(classification["predicted_category"]),
                )
                recommendations = generate_skill_gap_and_recommendations(
                    parsed,
                    job_match,
                    predicted_category=str(classification["predicted_category"]),
                )

            if compare_all:
                jobs_pool = list(SAMPLE_JOBS)
                if job_description:
                    jobs_pool.insert(
                        0,
                        {
                            "id": "custom_selected",
                            "title": job_title,
                            "description": job_description,
                        },
                    )
                ranked_jobs = rank_jobs_for_resume(
                    parsed,
                    jobs_pool,
                    predicted_category=str(classification["predicted_category"]),
                )

            return jsonify(
                {
                    "success": True,
                    "resume": parsed,
                    "classification": classification,
                    "job_match": job_match,
                    "recommendations": recommendations,
                    "ranked_jobs": ranked_jobs,
                }
            )
        except (ResumeParseError, JobMatchError, ValueError, FileNotFoundError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover
            return jsonify({"success": False, "error": f"Unexpected server error: {exc}"}), 500

    @app.route("/api/match", methods=["POST"])
    def match_job():
        try:
            payload = request.get_json(silent=True) or {}
            raw_text = str(payload.get("resume_text") or "").strip()
            sample_id = str(payload.get("sample_resume_id") or "").strip()
            if not raw_text and sample_id:
                raw_text, filename = load_sample_resume_text(sample_id)
            else:
                filename = str(payload.get("filename") or "Resume.txt")

            parsed = parse_resume_text(raw_text, filename=filename)
            classification = predict_resume_category(parsed["raw_text"])

            job_title = str(payload.get("job_title") or "Target Job Role").strip()
            job_description = str(payload.get("job_description") or "").strip()
            if not job_description:
                raise JobMatchError("Job description cannot be empty.")

            job_match = match_resume_to_job(
                parsed,
                job_title=job_title,
                job_description=job_description,
                predicted_category=str(classification["predicted_category"]),
            )
            recommendations = generate_skill_gap_and_recommendations(
                parsed,
                job_match,
                predicted_category=str(classification["predicted_category"]),
            )

            return jsonify(
                {
                    "success": True,
                    "classification": classification,
                    "job_match": job_match,
                    "recommendations": recommendations,
                }
            )
        except (ResumeParseError, JobMatchError, ValueError, FileNotFoundError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 400

    @app.route("/api/rank-jobs", methods=["POST"])
    def rank_jobs():
        try:
            payload = request.get_json(silent=True) or {}
            raw_text = str(payload.get("resume_text") or "").strip()
            sample_id = str(payload.get("sample_resume_id") or "").strip()
            if not raw_text and sample_id:
                raw_text, filename = load_sample_resume_text(sample_id)
            else:
                filename = str(payload.get("filename") or "Resume.txt")

            parsed = parse_resume_text(raw_text, filename=filename)
            classification = predict_resume_category(parsed["raw_text"])

            jobs = payload.get("jobs")
            if not jobs or not isinstance(jobs, list):
                jobs = list(SAMPLE_JOBS)

            ranking = rank_jobs_for_resume(
                parsed,
                jobs,
                predicted_category=str(classification["predicted_category"]),
            )
            best_match = ranking["best_match"]
            recommendations = generate_skill_gap_and_recommendations(
                parsed,
                best_match,
                predicted_category=str(classification["predicted_category"]),
            )

            return jsonify(
                {
                    "success": True,
                    "classification": classification,
                    "ranking": ranking,
                    "best_recommendations": recommendations,
                }
            )
        except (ResumeParseError, JobMatchError, ValueError, FileNotFoundError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 400

    @app.route("/api/rank-resumes", methods=["POST"])
    def rank_resumes():
        try:
            payload = request.get_json(silent=True) or {}
            job_title = str(payload.get("job_title") or "Target Role").strip()
            job_description = str(payload.get("job_description") or "").strip()
            if not job_description or len(job_description) < config.MIN_JOB_DESCRIPTION_LENGTH:
                raise JobMatchError("Job description is empty or too short.")

            resumes_input = payload.get("resumes") or []
            if not isinstance(resumes_input, list) or len(resumes_input) == 0:
                raise ResumeParseError("Provide at least one resume to compare.")

            parsed_resumes = []
            for idx, item in enumerate(resumes_input):
                if isinstance(item, dict) and item.get("sample_resume_id"):
                    txt, fname = load_sample_resume_text(str(item["sample_resume_id"]))
                else:
                    txt = str(item.get("text") or "")
                    fname = str(item.get("filename") or f"Candidate_{idx + 1}.txt")
                parsed_resumes.append(parse_resume_text(txt, filename=fname))

            ranked = rank_resumes_for_job(parsed_resumes, job_title=job_title, job_description=job_description)
            return jsonify({"success": True, "ranked_resumes": ranked})
        except (ResumeParseError, JobMatchError, ValueError, FileNotFoundError) as exc:
            return jsonify({"success": False, "error": str(exc)}), 400

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
