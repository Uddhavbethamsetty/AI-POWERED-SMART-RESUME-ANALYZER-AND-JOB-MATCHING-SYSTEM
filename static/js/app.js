/* Frontend controller for SmartResume AI */

const state = {
  sampleJobs: [],
  sampleResumes: [],
  lastAnalysis: null,
  charts: {
    category: null,
    jobRanking: null,
    skillGap: null,
    modelComparison: null,
    datasetDist: null,
  },
};

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  bindEvents();
  loadSamples();
  loadModelMetrics();
  addCustomJdSlot();
  addCustomJdSlot();
});

function initTheme() {
  const saved = localStorage.getItem("smartresume_theme") || "light";
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-bs-theme", theme);
  localStorage.setItem("smartresume_theme", theme);
  const icon = document.getElementById("themeIcon");
  const label = document.getElementById("themeLabel");
  if (theme === "dark") {
    icon.className = "bi bi-sun-fill me-1";
    label.textContent = "Light Mode";
  } else {
    icon.className = "bi bi-moon-stars-fill me-1";
    label.textContent = "Dark Mode";
  }
  // Re-render charts so grid/tick colors match the active theme
  if (state.lastAnalysis) {
    renderChartsFromAnalysis(state.lastAnalysis);
  }
}

function bindEvents() {
  document.getElementById("themeToggleBtn").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-bs-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("resumeFileInput");
  document.getElementById("browseFileBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length > 0) {
      fileInput.files = e.dataTransfer.files;
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  document.getElementById("sampleResumeSelect").addEventListener("change", (e) => {
    if (e.target.value) {
      // Clear file selection so sample takes precedence clearly
      fileInput.value = "";
      document.getElementById("selectedFileBadge").classList.add("d-none");
    }
  });

  document.getElementById("quickSampleResumeBtn").addEventListener("click", () => {
    const select = document.getElementById("sampleResumeSelect");
    if (select.options.length > 1) {
      select.selectedIndex = 1;
      fileInput.value = "";
      document.getElementById("selectedFileBadge").classList.add("d-none");
    }
    if (!document.getElementById("jobDescriptionInput").value.trim() && state.sampleJobs.length > 0) {
      selectSampleJob(state.sampleJobs[0]);
    }
    showAlert("Loaded a built-in sample resume and job description. Click 'Analyse Resume & Match Job' to inspect results.", "info");
  });

  document.getElementById("analyzeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runAnalysis();
  });

  document.getElementById("resetBtn").addEventListener("click", resetDashboard);
  document.getElementById("addCustomJdBtn").addEventListener("click", addCustomJdSlot);
  document.getElementById("runCustomRankBtn").addEventListener("click", rankCustomJobs);
}

function handleFileSelection(file) {
  const badge = document.getElementById("selectedFileBadge");
  const nameSpan = document.getElementById("selectedFileName");
  nameSpan.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  badge.classList.remove("d-none");
  document.getElementById("sampleResumeSelect").value = "";
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    if (!data.success) return;

    state.sampleJobs = data.sample_jobs || [];
    state.sampleResumes = data.sample_resumes || [];

    const select = document.getElementById("sampleResumeSelect");
    state.sampleResumes.forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      select.appendChild(opt);
    });

    const jobBtns = document.getElementById("sampleJobButtons");
    jobBtns.innerHTML = "";
    state.sampleJobs.forEach((job) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-outline-primary btn-sm rounded-pill";
      btn.textContent = job.title.split("(")[0].trim();
      btn.addEventListener("click", () => selectSampleJob(job));
      jobBtns.appendChild(btn);
    });
  } catch (err) {
    showAlert("Could not load sample resumes and job descriptions.", "warning");
  }
}

function selectSampleJob(job) {
  document.getElementById("jobTitleInput").value = job.title;
  document.getElementById("jobDescriptionInput").value = job.description;
}

async function runAnalysis() {
  const fileInput = document.getElementById("resumeFileInput");
  const sampleId = document.getElementById("sampleResumeSelect").value;
  const pastedText = document.getElementById("resumeTextInput").value.trim();
  const jobTitle = document.getElementById("jobTitleInput").value.trim();
  const jobDesc = document.getElementById("jobDescriptionInput").value.trim();
  const compareAll = document.getElementById("compareAllJobsSwitch").checked;

  if (!fileInput.files.length && !sampleId && !pastedText) {
    showAlert("Please upload a PDF/DOCX resume, choose a sample resume, or paste resume text.", "danger");
    return;
  }

  const formData = new FormData();
  if (fileInput.files.length) {
    formData.append("resume_file", fileInput.files[0]);
  } else if (sampleId) {
    formData.append("sample_resume_id", sampleId);
  } else {
    formData.append("resume_text", pastedText);
  }

  if (jobTitle) formData.append("job_title", jobTitle);
  if (jobDesc) formData.append("job_description", jobDesc);
  formData.append("compare_all_jobs", compareAll ? "true" : "false");

  setLoading(true, "Analyzing Resume with AI & NLP...");
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok || !data.success) {
      throw new Error(data.error || "Analysis failed.");
    }

    state.lastAnalysis = data;
    renderAnalysisResults(data);
    showAlert("Resume analysis and job matching completed successfully!", "success");

    // Switch automatically to Resume Analysis or Job Matching tab for immediate feedback
    const targetTabId = data.job_match ? "tab-matching-btn" : "tab-resume-btn";
    bootstrap.Tab.getOrCreateInstance(document.getElementById(targetTabId)).show();
  } catch (err) {
    showAlert(err.message, "danger");
  } finally {
    setLoading(false);
  }
}

function renderAnalysisResults(data) {
  const { resume, classification, job_match, recommendations, ranked_jobs } = data;

  // KPIs
  document.getElementById("kpiCategory").textContent = classification.predicted_category || "UNKNOWN";
  document.getElementById("kpiSkills").textContent = resume.skills.skill_count || 0;
  document.getElementById("kpiMatchScore").textContent = job_match
    ? `${job_match.overall_match_percentage}%`
    : ranked_jobs?.best_match
      ? `${ranked_jobs.best_match.overall_match_percentage}%`
      : "--%";
  document.getElementById("kpiBestRole").textContent = ranked_jobs?.best_match
    ? ranked_jobs.best_match.job_title
    : job_match?.job_title || "--";

  // Resume Analysis Tab
  document.getElementById("resumeEmptyState").classList.add("d-none");
  document.getElementById("resumeResultContent").classList.remove("d-none");

  document.getElementById("candName").textContent = resume.candidate_name || "Candidate";
  document.getElementById("candFilename").textContent = resume.filename || "Resume";
  document.getElementById("predCategoryBadge").textContent = classification.predicted_category || "UNKNOWN";
  document.getElementById("predConfidenceBadge").textContent = `${classification.confidence || 0}% confidence`;
  document.getElementById("candEmail").textContent = resume.email || "Not found";
  document.getElementById("candPhone").textContent = resume.phone || "Not found";
  document.getElementById("candLinkedin").textContent = resume.linkedin || "Not found";
  document.getElementById("candGithub").textContent = resume.github || "Not found";
  document.getElementById("candExperience").textContent = resume.experience.years
    ? `${resume.experience.years} yrs (${resume.experience.level})`
    : resume.experience.level;
  document.getElementById("candSummary").textContent = resume.analysis_summary || "";

  document.getElementById("nlpRawWords").textContent = resume.nlp_summary.raw_word_count || 0;
  document.getElementById("nlpUniqueTokens").textContent = resume.nlp_summary.unique_token_count || 0;
  document.getElementById("nlpSentences").textContent = resume.nlp_summary.sentence_count || 0;

  // Education & Experience highlights
  const eduList = document.getElementById("candEducationList");
  eduList.innerHTML = resume.education.length
    ? resume.education.map((e) => `<li class="mb-1">${escapeHtml(e)}</li>`).join("")
    : `<li class="text-muted">No degree details explicitly detected.</li>`;

  const expList = document.getElementById("candExpHighlights");
  expList.innerHTML = resume.experience.highlights.length
    ? resume.experience.highlights.map((h) => `<li class="mb-1">${escapeHtml(h)}</li>`).join("")
    : `<li class="text-muted">No experience bullet highlights detected.</li>`;

  // Categorized skills
  document.getElementById("totalSkillsBadge").textContent = `${resume.skills.skill_count} Skills`;
  const catContainer = document.getElementById("categorizedSkillsContainer");
  const cats = Object.entries(resume.skills.categorized_skills || {});
  catContainer.innerHTML = cats.length
    ? cats
        .map(
          ([cat, skills]) => `
        <div class="col-md-6 col-xl-4">
          <div class="p-3 rounded-3 bg-body-tertiary h-100">
            <div class="fw-semibold small mb-2">${escapeHtml(cat)}</div>
            <div class="d-flex flex-wrap gap-1">
              ${skills.map((s) => `<span class="badge bg-primary-subtle text-primary">${escapeHtml(s)}</span>`).join("")}
            </div>
          </div>
        </div>`
        )
        .join("")
    : `<div class="col-12 text-muted small">No taxonomy skills matched in this resume.</div>`;

  // Top keywords
  const kwContainer = document.getElementById("topKeywordsContainer");
  kwContainer.innerHTML = (resume.nlp_summary.top_keywords || [])
    .map((kw) => `<span class="badge bg-secondary-subtle text-secondary">${escapeHtml(kw)}</span>`)
    .join("");

  document.getElementById("rawResumeTextBox").textContent = resume.raw_text || "";

  // Job Matching Tab
  const activeMatch = job_match || ranked_jobs?.best_match || null;
  if (activeMatch || ranked_jobs) {
    document.getElementById("matchingEmptyState").classList.add("d-none");
    document.getElementById("matchingResultContent").classList.remove("d-none");
  }

  if (activeMatch) {
    document.getElementById("matchOverallPct").textContent = `${activeMatch.overall_match_percentage}%`;
    document.getElementById("matchOverallBar").style.width = `${activeMatch.overall_match_percentage}%`;
    document.getElementById("matchJobTitleLabel").textContent = activeMatch.job_title;
    document.getElementById("matchCosineScore").textContent = Number(activeMatch.tfidf_cosine_similarity).toFixed(3);
    document.getElementById("matchCosinePct").textContent = `${activeMatch.tfidf_similarity_percentage}%`;
    document.getElementById("matchSkillPct").textContent = `${activeMatch.skill_match_percentage}%`;
    document.getElementById("matchSkillRatio").textContent = `${activeMatch.matched_skills.length} / ${activeMatch.required_skills.length} required skills matched`;
    document.getElementById("matchExplanationText").textContent = activeMatch.explanation;

    const sharedBox = document.getElementById("sharedTermsBadges");
    sharedBox.innerHTML = (activeMatch.shared_tfidf_terms || []).length
      ? activeMatch.shared_tfidf_terms
          .map((t) => `<span class="badge bg-info-subtle text-info">${escapeHtml(t)}</span>`)
          .join("")
      : `<span class="text-muted small">No shared n-gram keywords</span>`;
  }

  if (ranked_jobs && ranked_jobs.ranked_jobs) {
    renderRankedJobsTable(ranked_jobs);
  }

  // Skill Gap & Recommendations Tab
  if (recommendations) {
    renderRecommendations(recommendations);
  } else if (ranked_jobs?.best_match) {
    // Request recommendations for best match if user did not enter a custom JD
    fetchBestMatchRecommendations(resume.raw_text, ranked_jobs.best_match);
  }

  renderChartsFromAnalysis(data);
}

async function fetchBestMatchRecommendations(resumeText, bestJob) {
  const matchedJobObj = state.sampleJobs.find((j) => j.title === bestJob.job_title);
  if (!matchedJobObj) return;
  try {
    const res = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_text: resumeText,
        job_title: matchedJobObj.title,
        job_description: matchedJobObj.description,
      }),
    });
    const payload = await res.json();
    if (payload.success && payload.recommendations) {
      state.lastAnalysis.recommendations = payload.recommendations;
      renderRecommendations(payload.recommendations);
      renderSkillGapChart(payload.recommendations);
    }
  } catch (_) {}
}

function renderRankedJobsTable(rankingData) {
  const tbody = document.getElementById("rankedJobsTableBody");
  const best = rankingData.best_match;
  document.getElementById("bestMatchBadge").textContent = best ? `Best: ${best.job_title}` : "Ranked";

  tbody.innerHTML = (rankingData.ranked_jobs || [])
    .map((job) => {
      const badgeCls =
        job.overall_match_percentage >= 70
          ? "bg-success"
          : job.overall_match_percentage >= 45
            ? "bg-warning text-dark"
            : "bg-secondary";
      return `
        <tr>
          <td><span class="badge bg-primary-subtle text-primary">#${job.rank}</span></td>
          <td class="fw-semibold">${escapeHtml(job.job_title)}</td>
          <td><span class="badge ${badgeCls}">${job.overall_match_percentage}%</span></td>
          <td>${Number(job.tfidf_cosine_similarity).toFixed(3)}</td>
          <td>${job.matched_skills.length}/${job.required_skills.length}</td>
        </tr>`;
    })
    .join("");
}

function renderRecommendations(rec) {
  document.getElementById("skillGapEmptyState").classList.add("d-none");
  document.getElementById("skillGapResultContent").classList.remove("d-none");

  document.getElementById("matchedCountBadge").textContent = rec.matched_skill_count;
  document.getElementById("missingCountBadge").textContent = rec.missing_skill_count;
  document.getElementById("recommendedCountBadge").textContent = rec.recommended_skill_count;

  document.getElementById("matchedSkillsBadges").innerHTML = rec.matched_skills.length
    ? rec.matched_skills.map((s) => `<span class="skill-pill skill-pill-green"><i class="bi bi-check2"></i>${escapeHtml(s)}</span>`).join("")
    : `<span class="text-muted small">No direct required skills matched.</span>`;

  document.getElementById("missingSkillsBadges").innerHTML = rec.missing_skills.length
    ? rec.missing_skills.map((s) => `<span class="skill-pill skill-pill-red"><i class="bi bi-x"></i>${escapeHtml(s)}</span>`).join("")
    : `<span class="text-success small">Zero missing skills! Great alignment.</span>`;

  document.getElementById("recommendedSkillsBadges").innerHTML = rec.recommended_skills.length
    ? rec.recommended_skills.map((s) => `<span class="skill-pill skill-pill-blue"><i class="bi bi-plus"></i>${escapeHtml(s)}</span>`).join("")
    : `<span class="text-muted small">No extra recommendations needed.</span>`;

  document.getElementById("completenessPctLabel").textContent = `${rec.completeness_score}%`;
  document.getElementById("completenessBar").style.width = `${rec.completeness_score}%`;

  const checkLabels = {
    has_email: "Email Address",
    has_phone: "Phone Number",
    has_links: "LinkedIn / GitHub",
    has_education: "Education Details",
    has_experience: "Experience Section",
    has_sufficient_skills: "5+ Verified Skills",
  };
  document.getElementById("completenessChecklist").innerHTML = Object.entries(rec.completeness_checks || {})
    .map(
      ([k, ok]) => `
      <div class="col-6">
        <i class="bi ${ok ? "bi-check-circle-fill text-success" : "bi-dash-circle text-danger"} me-1"></i>
        ${checkLabels[k] || k}
      </div>`
    )
    .join("");

  document.getElementById("strengthsList").innerHTML = (rec.strengths || [])
    .map((s) => `<li>${escapeHtml(s)}</li>`)
    .join("");
  document.getElementById("improvementsList").innerHTML = (rec.areas_for_improvement || [])
    .map((s) => `<li>${escapeHtml(s)}</li>`)
    .join("");
  document.getElementById("tipsList").innerHTML = (rec.resume_improvement_tips || [])
    .map((t) => `<li class="list-group-item bg-transparent px-0"><i class="bi bi-arrow-right-circle text-primary me-2"></i>${escapeHtml(t)}</li>`)
    .join("");
}

function addCustomJdSlot() {
  const container = document.getElementById("customJdList");
  const idx = container.children.length + 1;
  const col = document.createElement("div");
  col.className = "col-md-6";
  col.innerHTML = `
    <div class="p-3 rounded-3 bg-body-tertiary custom-jd-item">
      <input type="text" class="form-control form-control-sm mb-2 custom-jd-title" placeholder="Custom Job Title #${idx}" />
      <textarea class="form-control form-control-sm custom-jd-desc" rows="3" placeholder="Paste job description #${idx}..."></textarea>
    </div>`;
  container.appendChild(col);
}

async function rankCustomJobs() {
  if (!state.lastAnalysis?.resume?.raw_text) {
    showAlert("Analyze a resume first before ranking custom job descriptions.", "warning");
    return;
  }

  const jobs = [];
  document.querySelectorAll(".custom-jd-item").forEach((el, idx) => {
    const title = el.querySelector(".custom-jd-title").value.trim() || `Custom Job #${idx + 1}`;
    const desc = el.querySelector(".custom-jd-desc").value.trim();
    if (desc.length >= 20) {
      jobs.push({ id: `custom_${idx + 1}`, title, description: desc });
    }
  });

  if (!jobs.length) {
    showAlert("Enter at least one custom job description (minimum 20 characters) to rank.", "warning");
    return;
  }

  setLoading(true, "Ranking Custom Job Descriptions...");
  try {
    const res = await fetch("/api/rank-jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_text: state.lastAnalysis.resume.raw_text,
        jobs,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || "Ranking failed.");

    state.lastAnalysis.ranked_jobs = data.ranking;
    renderRankedJobsTable(data.ranking);
    renderJobRankingChart(data.ranking);
    showAlert(`Ranked ${data.ranking.total_jobs_compared} custom job descriptions!`, "success");
  } catch (err) {
    showAlert(err.message, "danger");
  } finally {
    setLoading(false);
  }
}

async function loadModelMetrics() {
  try {
    const res = await fetch("/api/model-metrics");
    const data = await res.json();
    if (!data.success || !data.metrics) return;
    const m = data.metrics;

    document.getElementById("modelBestName").textContent = m.best_model_name || "Logistic Regression";
    document.getElementById("modelAccuracy").textContent = `${(m.best_metrics.accuracy * 100).toFixed(2)}%`;
    document.getElementById("modelF1").textContent = `${(m.best_metrics.f1_weighted * 100).toFixed(2)}%`;
    document.getElementById("modelDatasetSize").textContent = `${m.dataset_total_rows} (${m.num_categories} classes)`;

    const tbody = document.getElementById("perClassReportBody");
    const entries = Object.entries(m.per_class_report || {});
    tbody.innerHTML = entries
      .map(
        ([cat, r]) => `
        <tr>
          <td class="fw-semibold">${escapeHtml(cat)}</td>
          <td>${(r.precision * 100).toFixed(1)}%</td>
          <td>${(r.recall * 100).toFixed(1)}%</td>
          <td><span class="badge bg-primary-subtle text-primary">${(r.f1_score * 100).toFixed(1)}%</span></td>
          <td>${r.support}</td>
        </tr>`
      )
      .join("");

    renderModelCharts(m);
  } catch (_) {}
}

function chartThemeColors() {
  const isDark = document.documentElement.getAttribute("data-bs-theme") === "dark";
  return {
    text: isDark ? "#cbd5e1" : "#334155",
    grid: isDark ? "rgba(148, 163, 184, 0.15)" : "rgba(15, 23, 42, 0.08)",
  };
}

function renderChartsFromAnalysis(data) {
  if (data.classification?.top_predictions?.length) {
    renderCategoryChart(data.classification.top_predictions);
  }
  if (data.ranked_jobs?.ranked_jobs?.length) {
    renderJobRankingChart(data.ranked_jobs);
  }
  if (data.recommendations) {
    renderSkillGapChart(data.recommendations);
  }
}

function renderCategoryChart(topPredictions) {
  const ctx = document.getElementById("categoryChart");
  if (state.charts.category) state.charts.category.destroy();
  const colors = chartThemeColors();

  state.charts.category = new Chart(ctx, {
    type: "bar",
    data: {
      labels: topPredictions.map((p) => p.category),
      datasets: [
        {
          label: "Confidence (%)",
          data: topPredictions.map((p) => p.probability),
          backgroundColor: ["#2563eb", "#4f46e5", "#0ea5e9", "#6366f1", "#94a3b8"],
          borderRadius: 8,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { max: 100, ticks: { color: colors.text }, grid: { color: colors.grid } },
        y: { ticks: { color: colors.text }, grid: { display: false } },
      },
    },
  });
}

function renderJobRankingChart(rankingData) {
  const ctx = document.getElementById("jobRankingChart");
  if (state.charts.jobRanking) state.charts.jobRanking.destroy();
  const colors = chartThemeColors();
  const jobs = (rankingData.ranked_jobs || []).slice(0, 8);

  state.charts.jobRanking = new Chart(ctx, {
    type: "bar",
    data: {
      labels: jobs.map((j) => j.job_title.split("(")[0].trim()),
      datasets: [
        {
          label: "Overall Match %",
          data: jobs.map((j) => j.overall_match_percentage),
          backgroundColor: jobs.map((_, i) => (i === 0 ? "#198754" : "#2563eb")),
          borderRadius: 8,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { max: 100, ticks: { color: colors.text }, grid: { color: colors.grid } },
        y: { ticks: { color: colors.text }, grid: { display: false } },
      },
    },
  });
}

function renderSkillGapChart(rec) {
  const ctx = document.getElementById("skillGapChart");
  if (state.charts.skillGap) state.charts.skillGap.destroy();
  const colors = chartThemeColors();

  state.charts.skillGap = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Matching Skills", "Missing Skills", "Recommended Skills"],
      datasets: [
        {
          data: [rec.matched_skill_count, rec.missing_skill_count, rec.recommended_skill_count],
          backgroundColor: ["#198754", "#dc3545", "#0d6efd"],
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { color: colors.text } },
      },
    },
  });
}

function renderModelCharts(metrics) {
  const colors = chartThemeColors();
  const compCtx = document.getElementById("modelComparisonChart");
  if (state.charts.modelComparison) state.charts.modelComparison.destroy();

  const models = Object.keys(metrics.model_comparison || {});
  state.charts.modelComparison = new Chart(compCtx, {
    type: "bar",
    data: {
      labels: models,
      datasets: [
        {
          label: "Accuracy (%)",
          data: models.map((m) => (metrics.model_comparison[m].accuracy * 100).toFixed(2)),
          backgroundColor: "#2563eb",
          borderRadius: 6,
        },
        {
          label: "Weighted F1 (%)",
          data: models.map((m) => (metrics.model_comparison[m].f1_weighted * 100).toFixed(2)),
          backgroundColor: "#198754",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: colors.text } } },
      scales: {
        y: { max: 100, ticks: { color: colors.text }, grid: { color: colors.grid } },
        x: { ticks: { color: colors.text }, grid: { display: false } },
      },
    },
  });

  const distCtx = document.getElementById("datasetDistChart");
  if (state.charts.datasetDist) state.charts.datasetDist.destroy();
  const catEntries = Object.entries(metrics.category_counts || {});
  state.charts.datasetDist = new Chart(distCtx, {
    type: "bar",
    data: {
      labels: catEntries.map(([k]) => k),
      datasets: [
        {
          label: "Resumes",
          data: catEntries.map(([, v]) => v),
          backgroundColor: "#4f46e5",
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { ticks: { color: colors.text }, grid: { color: colors.grid } },
        x: { ticks: { color: colors.text, maxRotation: 60, minRotation: 45, font: { size: 9 } }, grid: { display: false } },
      },
    },
  });
}

function resetDashboard() {
  document.getElementById("analyzeForm").reset();
  document.getElementById("selectedFileBadge").classList.add("d-none");
  document.getElementById("kpiCategory").textContent = "Not Analyzed";
  document.getElementById("kpiSkills").textContent = "0";
  document.getElementById("kpiMatchScore").textContent = "--%";
  document.getElementById("kpiBestRole").textContent = "--";

  ["resume", "matching", "skillGap"].forEach((key) => {
    document.getElementById(`${key}EmptyState`).classList.remove("d-none");
    document.getElementById(`${key}ResultContent`).classList.add("d-none");
  });

  state.lastAnalysis = null;
  document.getElementById("alertContainer").innerHTML = "";
  bootstrap.Tab.getOrCreateInstance(document.getElementById("tab-home-btn")).show();
}

function setLoading(isLoading, title = "Processing...") {
  const overlay = document.getElementById("loadingOverlay");
  document.getElementById("loadingTitle").textContent = title;
  overlay.classList.toggle("d-none", !isLoading);
}

function showAlert(message, type = "info") {
  const container = document.getElementById("alertContainer");
  container.innerHTML = `
    <div class="alert alert-${type} alert-dismissible fade show rounded-3 shadow-sm" role="alert">
      ${escapeHtml(message)}
      <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    </div>`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
