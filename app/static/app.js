"use strict";

(() => {
  const MAX_QUESTION_LENGTH = 2000;
  const MAX_HISTORY_ITEMS = 12;

  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const questionError = document.getElementById("question-error");
  const submitButton = document.getElementById("submit-button");
  const clearButton = document.getElementById("clear-button");
  const presetButtons = Array.from(document.querySelectorAll(".preset-btn"));

  const healthDot = document.getElementById("health-dot");
  const healthLabel = document.getElementById("health-label");
  const healthMeta = document.getElementById("health-meta");

  const answerBadge = document.getElementById("answer-badge");
  const answerStatus = document.getElementById("answer-status");
  const answerContent = document.getElementById("answer-content");

  const metricLatency = document.getElementById("metric-latency");
  const metricSplit = document.getElementById("metric-split");
  const metricProvider = document.getElementById("metric-provider");
  const metricModel = document.getElementById("metric-model");
  const metricTokens = document.getElementById("metric-tokens");
  const metricCost = document.getElementById("metric-cost");
  const metricMath = document.getElementById("metric-math");

  const sourcesCount = document.getElementById("sources-count");
  const sourcesEmpty = document.getElementById("sources-empty");
  const sourcesList = document.getElementById("sources-list");

  const visualBadge = document.getElementById("visual-badge");
  const visualEmpty = document.getElementById("visual-empty");
  const visualMeta = document.getElementById("visual-meta");
  const visualLabelTitle = document.getElementById("visual-label-title");
  const visualLocation = document.getElementById("visual-location");
  const visualCaption = document.getElementById("visual-caption");
  const visualFigureBlock = document.getElementById("visual-figure-block");
  const visualImage = document.getElementById("visual-image");
  const visualFigcaption = document.getElementById("visual-figcaption");
  const visualDescription = document.getElementById("visual-description");

  const tablePreviewWrapper = document.getElementById("table-preview-wrapper");
  const previewTableCaption = document.getElementById("preview-table-caption");
  const previewTableHead = document.getElementById("preview-table-head");
  const previewTableBody = document.getElementById("preview-table-body");

  const historyCount = document.getElementById("history-count");
  const historyEmpty = document.getElementById("history-empty");
  const historyList = document.getElementById("history-list");

  if (!askForm || !questionInput || !submitButton) {
    return;
  }

  let hasInteracted = false;
  let isSubmitting = false;
  let activeVisualRequestId = 0;
  const queryHistory = [];

  const setBadge = (element, text, tone) => {
    element.textContent = text;
    element.className = `status-pill status-${tone}`;
  };

  const clearChildren = (node) => {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  };

  const getValidationError = (rawValue) => {
    const trimmed = rawValue.trim();
    if (trimmed.length === 0) {
      return "A non-empty textbook question is required before submission.";
    }
    if (trimmed.length > MAX_QUESTION_LENGTH) {
      return "Question length exceeds the 2000-character limit.";
    }
    return "";
  };

  const clearValidationState = () => {
    questionInput.setCustomValidity("");
    questionInput.classList.remove("user-invalid-fallback");
    questionInput.setAttribute("aria-invalid", "false");
    questionError.textContent = "";
  };

  const applyValidationState = (forceDisplay) => {
    const message = getValidationError(questionInput.value);
    questionInput.setCustomValidity(message);
    const isInvalid = message.length > 0;

    if (!isInvalid) {
      clearValidationState();
      return true;
    }

    if (forceDisplay) {
      questionInput.checkValidity();
      const matchesNativeUserInvalid = (() => {
        try {
          return questionInput.matches(":user-invalid");
        } catch (_err) {
          return false;
        }
      })();
      if (!matchesNativeUserInvalid) {
        questionInput.classList.add("user-invalid-fallback");
      }
      questionInput.setAttribute("aria-invalid", "true");
      questionError.textContent = message;
    }
    return false;
  };

  const renderAnswerParagraphs = (text) => {
    clearChildren(answerContent);
    const blocks = String(text || "")
      .split(/\n{2,}/)
      .map((part) => part.trim())
      .filter((part) => part.length > 0);

    if (blocks.length === 0) {
      const fallback = document.createElement("p");
      fallback.className = "empty-state";
      fallback.textContent = "No response text was returned.";
      answerContent.appendChild(fallback);
      return;
    }

    blocks.forEach((block) => {
      const paragraph = document.createElement("p");
      paragraph.textContent = block;
      answerContent.appendChild(paragraph);
    });
  };

  const renderTelemetry = (telemetry) => {
    metricLatency.textContent = `${telemetry.latencyMs} ms`;
    metricSplit.textContent = `${telemetry.retrievalMs} / ${telemetry.llmMs} ms`;
    metricProvider.textContent = telemetry.provider;
    metricModel.textContent = telemetry.model;
    metricTokens.textContent = `${telemetry.promptTokens} / ${telemetry.completionTokens}`;
    metricCost.textContent = `$${telemetry.estimatedCostUsd}`;

    if (telemetry.mathEngineUsed) {
      setBadge(metricMath, "Math Engine: Active", "ok");
    } else {
      setBadge(metricMath, "Math Engine: Inactive", "neutral");
    }
  };

  const resetVisualInspector = (emptyMessage) => {
    setBadge(visualBadge, "No selection", "neutral");
    visualEmpty.textContent = emptyMessage;
    visualEmpty.hidden = false;
    visualMeta.hidden = true;
    visualFigureBlock.hidden = true;
    visualDescription.hidden = true;
    tablePreviewWrapper.hidden = true;
    visualImage.removeAttribute("src");
  };

  const renderStructuredTable = (label, caption, columns, rows) => {
    clearChildren(previewTableHead);
    clearChildren(previewTableBody);

    previewTableCaption.textContent = caption ? `${label}: ${caption}` : label;

    const headRow = document.createElement("tr");
    columns.forEach((columnName) => {
      const th = document.createElement("th");
      th.setAttribute("scope", "col");
      th.textContent = String(columnName);
      headRow.appendChild(th);
    });
    previewTableHead.appendChild(headRow);

    rows.forEach((rowObj) => {
      const tr = document.createElement("tr");
      columns.forEach((columnName, columnIndex) => {
        const rawCell = Object.prototype.hasOwnProperty.call(rowObj, columnName)
          ? rowObj[columnName]
          : "";
        const cellText = rawCell === null || rawCell === undefined ? "" : String(rawCell);

        if (columnIndex === 0) {
          const rowHeader = document.createElement("th");
          rowHeader.setAttribute("scope", "row");
          rowHeader.textContent = cellText;
          tr.appendChild(rowHeader);
        } else {
          const td = document.createElement("td");
          td.setAttribute("data-label", String(columnName));
          td.textContent = cellText;
          tr.appendChild(td);
        }
      });
      previewTableBody.appendChild(tr);
    });

    tablePreviewWrapper.hidden = false;
  };

  const renderVisualArtifact = (visual) => {
    visualEmpty.hidden = true;
    visualMeta.hidden = false;

    const visualType = visual.type === "table" ? "Table" : "Figure";
    setBadge(visualBadge, visualType, visual.type === "table" ? "ok" : "busy");

    visualLabelTitle.textContent = visual.label || visualType;
    visualLocation.textContent = `${visual.section || "Reference Section"} | Page ${visual.page || ""}`;
    visualCaption.textContent = visual.caption || "";
    visualCaption.hidden = !visual.caption;

    if (visual.image_url) {
      visualImage.src = visual.image_url;
      visualImage.alt = visual.caption
        ? `${visual.label}: ${visual.caption}`
        : `${visual.label} preview`;
      visualFigcaption.textContent = visual.label || "Extracted visual preview";
      visualFigureBlock.hidden = false;
    } else {
      visualFigureBlock.hidden = true;
      visualImage.removeAttribute("src");
    }

    if (visual.description) {
      visualDescription.textContent = visual.description;
      visualDescription.hidden = false;
    } else {
      visualDescription.hidden = true;
    }

    if (
      visual.type === "table" &&
      Array.isArray(visual.columns) &&
      visual.columns.length > 0 &&
      Array.isArray(visual.rows)
    ) {
      renderStructuredTable(
        visual.label || "Table",
        visual.caption || "",
        visual.columns,
        visual.rows
      );
    } else {
      tablePreviewWrapper.hidden = true;
    }
  };

  const setSelectedSourceButton = (selectedButton) => {
    sourcesList.querySelectorAll(".source-btn").forEach((button) => {
      button.setAttribute("aria-pressed", button === selectedButton ? "true" : "false");
    });
  };

  const loadVisualByLabel = async (label, buttonElement) => {
    const requestId = ++activeVisualRequestId;
    if (buttonElement) {
      setSelectedSourceButton(buttonElement);
    }
    setBadge(visualBadge, "Loading", "busy");
    visualEmpty.textContent = `Loading visual preview for ${label}.`;
    visualEmpty.hidden = false;
    visualMeta.hidden = true;
    visualFigureBlock.hidden = true;
    visualDescription.hidden = true;
    tablePreviewWrapper.hidden = true;

    try {
      const response = await fetch(`/api/visuals/${encodeURIComponent(label)}`, {
        headers: { Accept: "application/json" },
      });
      if (requestId !== activeVisualRequestId) {
        return;
      }
      if (!response.ok) {
        resetVisualInspector(`Visual preview for ${label} is not available in the loaded catalog.`);
        setBadge(visualBadge, "Unavailable", "warn");
        return;
      }
      const payload = await response.json();
      if (requestId !== activeVisualRequestId) {
        return;
      }
      renderVisualArtifact(payload);
    } catch (_error) {
      if (requestId !== activeVisualRequestId) {
        return;
      }
      resetVisualInspector(`Unable to retrieve visual preview for ${label}.`);
      setBadge(visualBadge, "Error", "error");
    }
  };

  const renderSources = (sources) => {
    clearChildren(sourcesList);
    const list = Array.isArray(sources) ? sources : [];
    const noun = list.length === 1 ? "source" : "sources";
    sourcesCount.textContent = `${list.length} ${noun}`;

    if (list.length === 0) {
      sourcesEmpty.hidden = false;
      sourcesList.hidden = true;
      resetVisualInspector("No figure or table citation was returned for the active query.");
      return;
    }

    sourcesEmpty.hidden = true;
    sourcesList.hidden = false;

    let firstVisualTarget = null;

    list.forEach((source) => {
      const li = document.createElement("li");
      const hasVisualPreview =
        (source.type === "figure" || source.type === "table") &&
        typeof source.label === "string" &&
        source.label.trim().length > 0;

      const container = hasVisualPreview
        ? document.createElement("button")
        : document.createElement("div");

      if (hasVisualPreview) {
        container.type = "button";
        container.className = "source-btn";
        container.setAttribute("aria-pressed", "false");
        container.addEventListener("click", () => {
          loadVisualByLabel(source.label, container);
        });
        if (!firstVisualTarget) {
          firstVisualTarget = { label: source.label, button: container };
        }
      } else {
        container.className = "source-item-static";
      }

      const topRow = document.createElement("div");
      topRow.className = "source-top-row";

      const badge = document.createElement("span");
      const safeType = ["figure", "table", "formula", "text"].includes(source.type)
        ? source.type
        : "text";
      badge.className = `source-type-badge badge-${safeType}`;
      badge.textContent = safeType;

      const pageSpan = document.createElement("span");
      pageSpan.className = "source-page";
      pageSpan.textContent = `Page ${source.page}`;

      topRow.appendChild(badge);
      topRow.appendChild(pageSpan);

      const sectionSpan = document.createElement("span");
      sectionSpan.className = "source-section";
      sectionSpan.textContent = source.section || "Unspecified Section";

      container.appendChild(topRow);
      container.appendChild(sectionSpan);

      if (source.label) {
        const labelSpan = document.createElement("span");
        labelSpan.className = "source-label";
        labelSpan.textContent = hasVisualPreview
          ? `${source.label} (Inspect visual)`
          : source.label;
        container.appendChild(labelSpan);
      }

      li.appendChild(container);
      sourcesList.appendChild(li);
    });

    if (firstVisualTarget) {
      loadVisualByLabel(firstVisualTarget.label, firstVisualTarget.button);
    } else {
      resetVisualInspector("Returned citations reference textbook prose or formulas without a figure or table crop.");
    }
  };

  const renderHistory = () => {
    clearChildren(historyList);
    const noun = queryHistory.length === 1 ? "query" : "queries";
    historyCount.textContent = `${queryHistory.length} ${noun}`;

    if (queryHistory.length === 0) {
      historyEmpty.hidden = false;
      historyList.hidden = true;
      return;
    }

    historyEmpty.hidden = true;
    historyList.hidden = false;

    queryHistory.forEach((entry) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-btn";

      const questionText = document.createElement("span");
      questionText.className = "history-question";
      questionText.textContent = entry.question;

      const metaText = document.createElement("span");
      metaText.className = "history-meta";
      const sourceNoun = entry.sources.length === 1 ? "citation" : "citations";
      metaText.textContent = `${entry.sources.length} ${sourceNoun} | ${entry.telemetry.latencyMs} ms | ${entry.telemetry.provider}`;

      button.appendChild(questionText);
      button.appendChild(metaText);

      button.addEventListener("click", () => {
        questionInput.value = entry.question;
        clearValidationState();
        setBadge(answerBadge, "Verified", "ok");
        answerStatus.textContent = `Loaded archived answer with ${entry.sources.length} ${sourceNoun} (${entry.telemetry.latencyMs} ms).`;
        renderAnswerParagraphs(entry.answer);
        renderTelemetry(entry.telemetry);
        renderSources(entry.sources);
      });

      li.appendChild(button);
      historyList.appendChild(li);
    });
  };

  const refreshHealth = async () => {
    try {
      const response = await fetch("/health", {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        healthDot.className = "status-dot dot-error";
        healthLabel.textContent = "Health Check Failed";
        healthMeta.textContent = `HTTP ${response.status} returned by health endpoint.`;
        return;
      }
      const data = await response.json();
      if (data.status === "ok") {
        healthDot.className = "status-dot dot-ok";
        healthLabel.textContent = "Service Ready";
      } else {
        healthDot.className = "status-dot dot-warn";
        healthLabel.textContent = "Service Degraded";
      }
      healthMeta.textContent = `${data.pdf_pages} pages | ${data.chunks_indexed} chunks | ${data.tables_indexed} tables | ${data.figures_indexed} figures`;
    } catch (_err) {
      healthDot.className = "status-dot dot-error";
      healthLabel.textContent = "Service Unreachable";
      healthMeta.textContent = "Unable to connect to the backend health endpoint.";
    }
  };

  const extractTelemetryHeaders = (headers) => ({
    latencyMs: headers.get("X-Latency-Ms") || "0.00",
    retrievalMs: headers.get("X-Retrieval-Latency-Ms") || "0.00",
    llmMs: headers.get("X-LLM-Latency-Ms") || "0.00",
    provider: headers.get("X-LLM-Provider") || "unknown",
    model: headers.get("X-LLM-Model") || "unknown",
    promptTokens: headers.get("X-Prompt-Tokens") || "0",
    completionTokens: headers.get("X-Completion-Tokens") || "0",
    estimatedCostUsd: headers.get("X-Estimated-Cost-USD") || "0.000000",
    mathEngineUsed: (headers.get("X-Math-Engine-Used") || "").toLowerCase() === "true",
  });

  const submitQuestion = async (question) => {
    isSubmitting = true;
    submitButton.disabled = true;
    submitButton.textContent = "Submitting...";
    setBadge(answerBadge, "Processing", "busy");
    answerStatus.textContent = "Retrieving textbook passages and synthesizing a grounded answer.";

    try {
      const response = await fetch("/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({ question }),
      });

      const body = await response.json().catch(() => ({}));

      if (!response.ok) {
        const detail =
          typeof body.detail === "string"
            ? body.detail
            : `Request failed with HTTP ${response.status}.`;
        setBadge(answerBadge, `HTTP ${response.status}`, "error");
        answerStatus.textContent = detail;
        renderAnswerParagraphs(detail);
        renderSources([]);
        return;
      }

      const telemetry = extractTelemetryHeaders(response.headers);
      const sources = Array.isArray(body.sources) ? body.sources : [];
      const answerText = typeof body.answer === "string" ? body.answer : "";
      const sourceNoun = sources.length === 1 ? "citation" : "citations";

      setBadge(answerBadge, "Verified", "ok");
      answerStatus.textContent = `Answer generated with ${sources.length} ${sourceNoun} in ${telemetry.latencyMs} ms.`;
      renderAnswerParagraphs(answerText);
      renderTelemetry(telemetry);
      renderSources(sources);

      queryHistory.unshift({
        question,
        answer: answerText,
        sources,
        telemetry,
      });
      if (queryHistory.length > MAX_HISTORY_ITEMS) {
        queryHistory.length = MAX_HISTORY_ITEMS;
      }
      renderHistory();
      refreshHealth();
    } catch (_error) {
      setBadge(answerBadge, "Network Error", "error");
      answerStatus.textContent = "Network request to /ask failed before a response arrived.";
      renderAnswerParagraphs("The backend service did not respond to the query request.");
      renderSources([]);
    } finally {
      isSubmitting = false;
      submitButton.disabled = false;
      submitButton.textContent = "Submit Question";
    }
  };

  visualImage.addEventListener("error", () => {
    visualFigureBlock.hidden = true;
  });

  questionInput.addEventListener("input", () => {
    hasInteracted = true;
    const message = getValidationError(questionInput.value);
    if (message.length === 0) {
      clearValidationState();
    }
  });

  questionInput.addEventListener("blur", () => {
    if (hasInteracted) {
      applyValidationState(true);
    }
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      if (!isSubmitting) {
        askForm.requestSubmit();
      }
    }
  });

  askForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (isSubmitting) {
      return;
    }
    hasInteracted = true;
    const isValid = applyValidationState(true);
    if (!isValid) {
      questionInput.focus();
      return;
    }
    const cleanedQuestion = questionInput.value.trim();
    submitQuestion(cleanedQuestion);
  });

  if (clearButton) {
    clearButton.addEventListener("click", () => {
      questionInput.value = "";
      hasInteracted = false;
      clearValidationState();
      questionInput.focus();
    });
  }

  presetButtons.forEach((button) => {
    button.addEventListener("click", () => {
      if (isSubmitting) {
        return;
      }
      const presetQuestion = button.dataset.question || "";
      if (!presetQuestion) {
        return;
      }
      questionInput.value = presetQuestion;
      hasInteracted = true;
      clearValidationState();
      askForm.requestSubmit();
    });
  });

  refreshHealth();
})();
