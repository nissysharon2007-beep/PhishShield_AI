(() => {
  const HISTORY_KEY = "phishshield_scan_history_v1";
  const MAX_HISTORY = 30;

  let currentBreakdown = [];
  let currentCategory = "All";

  const el = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatPct(value, isRatio = true) {
    if (typeof value !== "number" || Number.isNaN(value)) return "--";
    const pct = isRatio ? value * 100 : value;
    return `${pct.toFixed(2)}%`;
  }

  function formatInt(value) {
    if (typeof value !== "number" || Number.isNaN(value)) return "--";
    return value.toLocaleString();
  }

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${target}`).classList.add("active");
    });
  });

  // Single vs Batch mode toggle
  el("mode-single-btn").addEventListener("click", () => {
    el("mode-single-btn").classList.add("active");
    el("mode-batch-btn").classList.remove("active");
    el("single-scan-form").classList.remove("hidden");
    el("batch-scan-form").classList.add("hidden");
    el("batch-result-area").classList.add("hidden");
    hideError();
  });

  el("mode-batch-btn").addEventListener("click", () => {
    el("mode-batch-btn").classList.add("active");
    el("mode-single-btn").classList.remove("active");
    el("batch-scan-form").classList.remove("hidden");
    el("single-scan-form").classList.add("hidden");
    el("single-result-area").classList.add("hidden");
    hideError();
  });

  // Sample URL chips
  document.querySelectorAll(".chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => {
      el("url-input").value = chip.dataset.sample || "";
      el("single-scan-form").dispatchEvent(new Event("submit", { cancelable: true }));
    });
  });

  // Feature category filters
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentCategory = btn.dataset.cat || "All";
      renderFeatureTable();
    });
  });

  function showError(msg) {
    const box = el("scan-error");
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function hideError() {
    el("scan-error").classList.add("hidden");
  }

  async function checkHealth() {
    const dot = el("model-status-dot");
    const text = el("model-status-text");
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.model_loaded) {
        dot.className = "dot dot-safe";
        text.textContent = `Random Forest Ready (${data.feature_count} features)`;
      } else {
        dot.className = "dot dot-danger";
        text.textContent = "Model Not Trained";
      }
    } catch {
      dot.className = "dot dot-danger";
      text.textContent = "Backend Unreachable";
    }
  }

  async function loadMetrics() {
    const errBox = el("metrics-error");
    try {
      const res = await fetch("/api/metrics");
      const payload = await res.json();
      if (!res.ok) {
        errBox.textContent = payload.error || "Unable to load model metrics.";
        errBox.classList.remove("hidden");
        return;
      }
      errBox.classList.add("hidden");
      renderMetrics(payload.metrics, payload.dataset_info);
    } catch {
      errBox.textContent = "Failed to fetch /api/metrics from Flask backend.";
      errBox.classList.remove("hidden");
    }
  }

  function renderMetrics(data, datasetInfo) {
    const m = data.metrics;
    const ds = data.dataset;
    const cm = m.confusion_matrix;

    el("metric-accuracy").textContent = formatPct(m.accuracy);
    el("metric-precision").textContent = formatPct(m.precision);
    el("metric-recall").textContent = formatPct(m.recall);
    el("metric-f1").textContent = formatPct(m.f1_score);
    el("metric-roc").textContent = formatPct(m.roc_auc);

    el("test-split-label").textContent = `Held-out test set (${formatInt(ds.test_samples)} URLs)`;
    el("cm-tn").textContent = formatInt(cm.true_negative);
    el("cm-fp").textContent = formatInt(cm.false_positive);
    el("cm-fn").textContent = formatInt(cm.false_negative);
    el("cm-tp").textContent = formatInt(cm.true_positive);

    const reportRows = [
      { label: "Legitimate (0)", ...m.per_class_report.legitimate },
      { label: "Phishing (1)", ...m.per_class_report.phishing },
    ];
    el("per-class-body").innerHTML = reportRows
      .map(
        (r) => `
        <tr>
          <td><strong>${escapeHtml(r.label)}</strong></td>
          <td class="mono">${formatPct(r.precision)}</td>
          <td class="mono">${formatPct(r.recall)}</td>
          <td class="mono">${formatPct(r.f1_score)}</td>
          <td class="mono">${formatInt(r.support)}</td>
        </tr>`
      )
      .join("");

    const topFeatures = (m.feature_importances || []).slice(0, 12);
    const maxImp = topFeatures.length ? topFeatures[0].importance : 1;
    el("importance-list").innerHTML = topFeatures
      .map((item) => {
        const widthPct = maxImp > 0 ? Math.max(4, (item.importance / maxImp) * 100) : 0;
        return `
          <div class="imp-row">
            <span class="mono" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</span>
            <div class="imp-track"><div class="imp-fill" style="width:${widthPct.toFixed(1)}%"></div></div>
            <span class="mono">${(item.importance * 100).toFixed(2)}%</span>
          </div>`;
      })
      .join("");

    el("trained-at-pill").textContent = `Trained: ${new Date(data.trained_at).toLocaleString()}`;

    const provItems = [
      { label: "Dataset", value: ds.name },
      { label: "Source", value: ds.source },
      { label: "Total Valid Samples", value: formatInt(ds.total_valid_samples) },
      { label: "Train / Test Split", value: `${formatInt(ds.train_samples)} / ${formatInt(ds.test_samples)}` },
      { label: "Legitimate Samples", value: formatInt(ds.class_distribution.legitimate) },
      { label: "Phishing Samples", value: formatInt(ds.class_distribution.phishing) },
      { label: "Trees (n_estimators)", value: String(data.hyperparameters.n_estimators) },
      { label: "Training Duration", value: `${data.training_duration_seconds}s` },
    ];
    if (datasetInfo && datasetInfo.sha256) {
      provItems.push({ label: "Dataset SHA-256 (prefix)", value: datasetInfo.sha256.slice(0, 16) + "..." });
    }

    el("provenance-grid").innerHTML = provItems
      .map(
        (p) => `
        <div class="prov-box">
          <span class="eyebrow">${escapeHtml(p.label)}</span>
          <strong class="mono">${escapeHtml(p.value)}</strong>
        </div>`
      )
      .join("");
  }

  function renderSingleResult(result) {
    el("single-result-area").classList.remove("hidden");

    const isPhishing = result.prediction === "Phishing";
    const verdictBadge = el("verdict-label");
    verdictBadge.textContent = result.prediction.toUpperCase();
    verdictBadge.className = `verdict-badge ${isPhishing ? "verdict-phishing" : "verdict-safe"}`;

    const riskPill = el("risk-level-pill");
    riskPill.textContent = `${result.risk_level} Risk`;
    riskPill.className = `risk-pill risk-${result.risk_level.toLowerCase()}`;

    el("confidence-value").textContent = `${result.confidence.toFixed(2)}%`;
    el("phishing-prob-text").textContent = `${result.phishing_probability.toFixed(2)}%`;

    const bar = el("phishing-prob-bar");
    bar.style.width = `${Math.min(100, Math.max(2, result.phishing_probability))}%`;
    if (result.phishing_probability >= 50) {
      bar.style.backgroundColor = "var(--danger)";
    } else if (result.phishing_probability >= 25) {
      bar.style.backgroundColor = "var(--warn)";
    } else {
      bar.style.backgroundColor = "var(--safe)";
    }

    el("parsed-scheme").textContent = result.parsed.scheme || "--";
    el("parsed-hostname").textContent = result.parsed.hostname || "--";
    el("parsed-path").textContent = result.parsed.path || "/";
    el("parsed-query").textContent = result.parsed.query || "(none)";

    const indicators = result.indicators || [];
    el("indicator-count").textContent = `${indicators.length} signal${indicators.length === 1 ? "" : "s"}`;
    el("signal-list").innerHTML = indicators.length
      ? indicators
          .map(
            (ind) => `
            <li class="signal-item">
              <span class="sev-tag sev-${escapeHtml(ind.severity)}">${escapeHtml(ind.severity)}</span>
              <span>${escapeHtml(ind.text)}</span>
            </li>`
          )
          .join("")
      : `<li class="signal-item"><span class="muted">No specific heuristic anomalies flagged.</span></li>`;

    currentBreakdown = result.feature_breakdown || [];
    renderFeatureTable();
  }

  function renderFeatureTable() {
    const rows =
      currentCategory === "All"
        ? currentBreakdown
        : currentBreakdown.filter((f) => f.category === currentCategory);

    el("feature-table-body").innerHTML = rows
      .map(
        (f) => `
        <tr>
          <td><strong>${escapeHtml(f.label)}</strong><div class="muted small mono">${escapeHtml(f.name)}</div></td>
          <td><span class="cat-pill">${escapeHtml(f.category)}</span></td>
          <td class="mono">${Number.isInteger(f.value) ? f.value : f.value.toFixed(4)}</td>
          <td class="muted">${escapeHtml(f.description)}</td>
        </tr>`
      )
      .join("");
  }

  // History persistence
  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function saveToHistory(result) {
    const items = loadHistory();
    items.unshift({
      timestamp: new Date().toISOString(),
      url: result.normalized_url,
      prediction: result.prediction,
      phishing_probability: result.phishing_probability,
      risk_level: result.risk_level,
    });
    const trimmed = items.slice(0, MAX_HISTORY);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(trimmed));
    renderHistory();
  }

  function renderHistory() {
    const items = loadHistory();
    el("history-count").textContent = String(items.length);
    const body = el("history-table-body");

    if (!items.length) {
      body.innerHTML = `<tr><td colspan="6" class="muted center-cell">No scans recorded yet.</td></tr>`;
      return;
    }

    body.innerHTML = items
      .map((item) => {
        const isPhish = item.prediction === "Phishing";
        return `
          <tr>
            <td class="muted small">${escapeHtml(new Date(item.timestamp).toLocaleTimeString())}</td>
            <td class="mono small" style="max-width:340px; word-break:break-all;">${escapeHtml(item.url)}</td>
            <td><span class="sev-tag ${isPhish ? "sev-high" : "sev-safe"}">${escapeHtml(item.prediction)}</span></td>
            <td class="mono">${Number(item.phishing_probability).toFixed(2)}%</td>
            <td><span class="risk-pill risk-${escapeHtml(item.risk_level.toLowerCase())}">${escapeHtml(item.risk_level)}</span></td>
            <td><button type="button" class="btn-secondary rescan-btn" data-url="${escapeHtml(item.url)}">Re-scan</button></td>
          </tr>`;
      })
      .join("");

    body.querySelectorAll(".rescan-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelector('[data-tab="scanner"]').click();
        el("mode-single-btn").click();
        el("url-input").value = btn.dataset.url || "";
        el("single-scan-form").dispatchEvent(new Event("submit", { cancelable: true }));
      });
    });
  }

  el("clear-history-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });

  // Single scan submit
  el("single-scan-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();

    const urlVal = el("url-input").value.trim();
    if (!urlVal) {
      showError("Please enter a URL to analyze.");
      return;
    }

    const btn = el("scan-submit-btn");
    btn.disabled = true;
    btn.querySelector(".btn-label").textContent = "Analyzing...";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: urlVal }),
      });
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || "Prediction failed.");
        return;
      }
      renderSingleResult(data);
      saveToHistory(data);
    } catch {
      showError("Network error communicating with Flask backend.");
    } finally {
      btn.disabled = false;
      btn.querySelector(".btn-label").textContent = "Analyze URL";
    }
  });

  // Batch scan submit
  el("batch-scan-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();

    const rawLines = el("batch-url-input")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);

    if (!rawLines.length) {
      showError("Please enter at least one URL for batch scanning.");
      return;
    }

    const btn = el("batch-submit-btn");
    btn.disabled = true;
    btn.textContent = "Scanning...";

    try {
      const res = await fetch("/api/batch-predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ urls: rawLines.slice(0, 25) }),
      });
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || "Batch prediction failed.");
        return;
      }

      el("batch-result-area").classList.remove("hidden");
      el("batch-summary-text").textContent = `${data.count} URL(s) analyzed`;
      el("batch-table-body").innerHTML = (data.results || [])
        .map((r) => {
          if (r.error) {
            return `
              <tr>
                <td class="mono small">${escapeHtml(r.input_url)}</td>
                <td colspan="4" class="muted">${escapeHtml(r.error)}</td>
              </tr>`;
          }
          const isPhish = r.prediction === "Phishing";
          return `
            <tr>
              <td class="mono small" style="max-width:360px; word-break:break-all;">${escapeHtml(r.normalized_url)}</td>
              <td><span class="sev-tag ${isPhish ? "sev-high" : "sev-safe"}">${escapeHtml(r.prediction)}</span></td>
              <td class="mono">${r.phishing_probability.toFixed(2)}%</td>
              <td class="mono">${r.confidence.toFixed(2)}%</td>
              <td><span class="risk-pill risk-${escapeHtml(r.risk_level.toLowerCase())}">${escapeHtml(r.risk_level)}</span></td>
            </tr>`;
        })
        .join("");
    } catch {
      showError("Network error during batch scan.");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Batch Scan";
    }
  });

  // Init
  checkHealth();
  loadMetrics();
  renderHistory();
})();
