"""Tests for trained ML resume classifier and Kaggle dataset evaluation metrics."""

from modules.resume_classifier import get_model_metrics, predict_resume_category


def test_model_metrics_exist_and_valid():
    metrics = get_model_metrics()
    assert metrics, "evaluation_metrics.json should be loaded"
    assert metrics["num_categories"] == 24
    assert metrics["dataset_total_rows"] >= 2480
    assert metrics["best_metrics"]["accuracy"] > 0.55
    assert metrics["best_metrics"]["precision_weighted"] > 0.55
    assert metrics["best_metrics"]["recall_weighted"] > 0.55
    assert metrics["best_metrics"]["f1_weighted"] > 0.55
    assert len(metrics["confusion_matrix"]) == 24


def test_predict_different_resume_categories():
    it_resume = (
        "Senior Software Developer and Systems Administrator. Experienced in Python, Java, SQL, "
        "Linux servers, Docker, Kubernetes, network troubleshooting, Active Directory, REST APIs, and AWS cloud."
    )
    it_pred = predict_resume_category(it_resume)
    assert it_pred["predicted_category"] == "INFORMATION-TECHNOLOGY"
    assert it_pred["confidence"] > 0
    assert len(it_pred["top_predictions"]) == 5

    acc_resume = (
        "Certified Public Accountant (CPA) with 6 years in corporate accounting, general ledger reconciliation, "
        "accounts payable, accounts receivable, GAAP compliance, tax preparation, QuickBooks, auditing, and financial statements."
    )
    acc_pred = predict_resume_category(acc_resume)
    assert acc_pred["predicted_category"] in {"ACCOUNTANT", "FINANCE"}

    hr_resume = (
        "Human Resources Manager specializing in full-cycle recruitment, talent acquisition, employee onboarding, "
        "payroll administration, HRIS, performance management, labor law compliance, and employee relations."
    )
    hr_pred = predict_resume_category(hr_resume)
    assert hr_pred["predicted_category"] == "HR"
