const $ = (id) => document.getElementById(id);
const modes = { fused: "仅融合影像", pair: "原始与融合对照", evidence: "图像对照与质检证据" };
const evaluationModes = { rules: "确定性规则基线", ...modes, assisted: "规则与模型辅助复核" };
const labels = { clear: "无明显疑点", seam: "疑似接缝", ghost: "疑似重影", uncertain: "不确定" };
const reviews = { confirmed: ["已确认", "good"], dismissed: ["已排除", "neutral"] };
const runStatuses = {
  queued: ["排队中", "neutral"], running: ["分析中", "progress"],
  completed: ["分析完成", "good"], failed: ["运行失败", "error"],
};
const activeStatuses = new Set(["queued", "running"]);
const dateFormat = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });
const state = {
  health: null, cases: [], case: null, runs: [], run: null, findingId: null,
  caseSequence: 0, runSequence: 0, casesSequence: 0, timer: null, starting: false, reviewing: false,
};

function node(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  return element;
}

function notice(id, text = "", tone = "info") {
  const target = $(id);
  target.textContent = text;
  target.dataset.tone = tone;
  target.hidden = !text;
}

async function request(path, { body, method = body === undefined ? "GET" : "POST" } = {}) {
  const aborter = new AbortController();
  const timeout = setTimeout(() => aborter.abort(), 20000);
  try {
    const response = await fetch(path, {
      method, cache: "no-store", signal: aborter.signal,
      headers: body === undefined ? { Accept: "application/json" } : {
        Accept: "application/json", "Content-Type": "application/json",
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data?.detail || data?.error?.message;
      const message = typeof detail === "string" ? detail : detail?.[0]?.msg;
      throw new Error(message || `请求失败（HTTP ${response.status}）。`);
    }
    if (!data || typeof data !== "object") throw new Error("服务未返回可读取的数据。");
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("请求超时。请刷新记录后重试。");
    if (error instanceof TypeError) throw new Error("无法连接影像质检服务，请重试。");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function safeUrl(value) {
  if (typeof value !== "string" || !value) return null;
  try {
    const url = new URL(value, location.href);
    if (url.origin === location.origin && ["http:", "https:"].includes(url.protocol) && !url.username && !url.password) {
      return url.href;
    }
  } catch {
    // Ignore invalid resource URLs.
  }
  return null;
}

function pathFor(resource, id) {
  return `/api/vision/${resource}/${encodeURIComponent(id)}`;
}

function modelKind(finding) {
  return Object.hasOwn(labels, finding.label) ? finding.label : "uncertain";
}

function ruleKind(finding) {
  return Object.hasOwn(labels, finding.rule?.label) ? finding.rule.label : null;
}

function kindOf(finding) {
  const model = modelKind(finding);
  const rule = ruleKind(finding);
  if (model === "seam" || model === "ghost") return model;
  if (rule === "seam" || rule === "ghost") return rule;
  return model === "uncertain" || rule === "uncertain" ? "uncertain" : "clear";
}

function findingLabel(finding) {
  const kind = kindOf(finding);
  if (finding.source === "coverage") return `覆盖检查 · ${labels[kind]}`;
  if (kind !== modelKind(finding)) return `规则提示 · ${labels[kind]}`;
  return labels[kind];
}

function findingPriority(finding) {
  const kind = kindOf(finding);
  return kind === "clear" ? 2 : kind === "uncertain" ? 1 : 0;
}

function findings() {
  return Array.isArray(state.run?.findings) ? state.run.findings : [];
}

function activeFinding() {
  return findings().find((entry) => String(entry.id) === state.findingId);
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "" : dateFormat.format(date);
}

function caseSource(item) {
  if (!item) return "等待案例记录";
  const kind = item.kind === "calibration" ? "受控缺陷注入案例" : item.kind === "scene" ? "普通场景" : "";
  return [kind, item.source].filter(Boolean).join(" · ") || "来源未提供";
}

function paintModelState() {
  const health = state.health;
  const target = $("vision-health");
  const title = $("vision-health-label");
  target.dataset.tone = health?.ready ? "good" : health ? "warn" : "neutral";
  title.textContent = health?.ready ? "视觉模型就绪" : health ? "视觉模型未就绪" : "检查视觉模型…";
  const details = [health?.model, health?.device].filter(Boolean).join(" · ");
  if (health?.ready && details) title.textContent += ` · ${details}`;
  target.title = health?.issue || details;
  $("vision-model-note").textContent = health?.ready
    ? details || "视觉模型已就绪"
    : health?.issue || (health ? "视觉模型暂不可用，仍可审阅已保存记录。" : "正在检查视觉模型状态");
  const submitting = state.starting;
  const running = activeStatuses.has(state.run?.status);
  const control = $("vision-start");
  control.disabled = !state.case || !health?.ready || submitting || running;
  control.textContent = submitting ? "正在提交…" : "运行视觉质检";
}

async function loadVisionHealth() {
  try {
    state.health = await request("/api/vision/health");
  } catch (error) {
    state.health = { ready: false, issue: error.message };
  }
  paintModelState();
}

function setImage(side, value) {
  const image = $(`vision-${side}`);
  const empty = $(`vision-${side}-empty`);
  const anchor = $(`vision-open-${side}`);
  const url = safeUrl(value);
  const title = side === "original" ? "原始参考" : "融合影像";
  image.hidden = true;
  empty.hidden = false;
  anchor.hidden = true;
  image.onload = null;
  image.onerror = null;
  if (!url) {
    image.removeAttribute("src");
    empty.textContent = state.case ? `此案例暂无${title}` : `等待${title}`;
    return;
  }
  empty.textContent = `正在读取${title}`;
  image.alt = `${state.case.name} · ${title}`;
  image.onload = () => {
    image.hidden = false;
    empty.hidden = true;
    anchor.href = url;
    anchor.hidden = false;
    paintBoxes();
  };
  image.onerror = () => { empty.textContent = `${title}暂无法读取`; };
  image.src = url;
  if (image.complete && image.naturalWidth) image.onload();
}

function renderCase() {
  const current = state.case;
  $("vision-case-source").textContent = caseSource(current);
  $("vision-viewer-title").textContent = current?.name || "影像对照";
  const width = current?.width;
  const height = current?.height;
  const known = Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0;
  const view = $("vision-comparison");
  if (known) {
    view.style.setProperty("--frame-ratio", `${width} / ${height}`);
    $("vision-size").textContent = `${width} × ${height} px`;
  } else {
    view.style.removeProperty("--frame-ratio");
    $("vision-size").textContent = current ? "尺寸未提供" : "选择案例查看影像";
  }
  setImage("original", current?.original_url);
  setImage("fused", current?.fused_url);
  paintModelState();
}

function updateCaseOptions() {
  const select = $("vision-case");
  select.replaceChildren(...state.cases.map((item) => new Option(item.name, String(item.id))));
  if (!state.cases.length) select.append(new Option("暂无可审阅的案例", ""));
  select.disabled = state.cases.length === 0;
  if (state.case) select.value = String(state.case.id);
}

function boxShape(box) {
  const width = state.case?.width;
  const height = state.case?.height;
  if (!width || !height || !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return null;
  const [x, y, w, h] = box;
  if (w <= 0 || h <= 0) return null;
  const left = Math.max(0, x);
  const top = Math.max(0, y);
  const right = Math.min(width, x + w);
  const bottom = Math.min(height, y + h);
  if (left >= right || top >= bottom) return null;
  return {
    left: 100 * left / width, top: 100 * top / height,
    width: 100 * (right - left) / width, height: 100 * (bottom - top) / height,
  };
}

function applyBox(element, proportions) {
  for (const [key, value] of Object.entries(proportions)) element.style[key] = `${value}%`;
}

function findingNumber(index) {
  return String(index + 1);
}

function reviewState(status) {
  return reviews[status] || ["待复核", "neutral"];
}

function addMarker(target, finding, index, source, kind, position, active) {
  const button = node("button", "vision-tile");
  button.type = "button";
  const number = findingNumber(index);
  const description = source === "rule" ? `规则提示 · ${labels[kind]}`
    : source === "coverage" || kind !== modelKind(finding) ? findingLabel(finding) : `模型判断 · ${labels[kind]}`;
  button.setAttribute("aria-label", `区域 ${number} · ${description}`);
  button.setAttribute("aria-pressed", String(active));
  button.dataset.kind = kind;
  button.dataset.source = source;
  button.dataset.review = finding.review || "";
  button.dataset.finding = String(finding.id);
  applyBox(button, position);
  button.append(node("span", "vision-tile-key", source === "rule" ? "规则" : number));
  button.addEventListener("click", () => chooseFinding(finding.id, source === "rule" ? "rule" : "box"));
  target.append(button);
}

function paintBoxes() {
  const target = $("vision-boxes");
  const mirror = $("vision-reference-box");
  const showClear = $("vision-show-clear").checked;
  target.replaceChildren();
  const selected = activeFinding();
  const selectedRule = selected && ruleKind(selected) && ruleKind(selected) !== "clear" ? boxShape(selected.rule?.box) : null;
  const selectedPosition = selectedRule || boxShape(selected?.box);
  mirror.hidden = !selectedPosition || $("vision-original").hidden || (!showClear && kindOf(selected) === "clear");
  if (selectedPosition) {
    applyBox(mirror, selectedPosition);
    mirror.dataset.kind = selectedRule ? ruleKind(selected) : kindOf(selected);
  }
  const source = $("vision-fused");
  if (source.hidden) return;
  for (const [index, finding] of findings().entries()) {
    const rule = ruleKind(finding);
    const rulePosition = rule && rule !== "clear" ? boxShape(finding.rule?.box) : null;
    const kind = rulePosition ? modelKind(finding) : kindOf(finding);
    const active = String(finding.id) === state.findingId;
    const position = boxShape(finding.box);
    if (position && (kind !== "clear" || showClear)) {
      addMarker(target, finding, index, finding.source || "model", kind, position, active);
    }
    if (rulePosition) addMarker(target, finding, index, "rule", rule, rulePosition, active);
  }
}

function summaryText(value) {
  if (typeof value === "string") return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  if (Array.isArray(value)) return value.map(summaryText).filter(Boolean).join(" · ");
  if (value && typeof value === "object") {
    return summaryText(value.text || value.message || value.summary || value.reason || value.quote)
      || Object.entries(value).map(([key, data]) => {
        const text = summaryText(data);
        return text ? `${key} ${text}` : "";
      }).filter(Boolean).join(" · ");
  }
  return "";
}

function evidenceNodes(data) {
  if (!Array.isArray(data)) {
    const text = summaryText(data);
    return text ? [node("p", "", text)] : [node("p", "muted", "该判断没有附加说明。")];
  }
  const list = node("ul");
  for (const item of data) {
    const text = summaryText(item);
    if (text) list.append(node("li", "", text));
  }
  return list.children.length ? [list] : [node("p", "muted", "该判断没有附加说明。")];
}

function evidenceEntry(title, data) {
  const entry = node("section", "vision-evidence-entry");
  entry.append(node("h4", "", title), ...evidenceNodes(data));
  return entry;
}

function paintEvidence() {
  const current = activeFinding();
  const target = $("vision-evidence");
  target.hidden = !current;
  if (!current) return;
  const index = findings().indexOf(current);
  const kind = kindOf(current);
  target.dataset.kind = kind;
  $("vision-evidence-title").textContent = `区域 ${findingNumber(index)} · ${findingLabel(current)}`;
  const [status, tone] = reviewState(current.review);
  $("vision-finding-review").dataset.tone = tone;
  $("vision-finding-review").textContent = status;
  $("vision-evidence-coords").textContent = boxShape(current.box)
    ? `像素范围 x ${current.box[0]} · y ${current.box[1]} · ${current.box[2]} × ${current.box[3]}` : "";
  const modelLabel = current.source === "coverage" ? "覆盖说明" : "模型判断";
  const evidence = [evidenceEntry(`${modelLabel} · ${labels[modelKind(current)]}`, current.evidence)];
  const rule = ruleKind(current);
  if (current.rule) {
    const details = evidenceEntry(`规则检查${rule ? ` · ${labels[rule]}` : ""}`, current.rule.evidence);
    if (boxShape(current.rule.box)) {
      const [x, y, w, h] = current.rule.box;
      details.append(node("p", "muted", `规则范围 x ${x} · y ${y} · ${w} × ${h}`));
    }
    if (current.rule.signals && Object.keys(current.rule.signals).length) {
      const signals = node("details", "report-raw");
      signals.append(node("summary", "", "查看规则信号"), node("pre", "", JSON.stringify(current.rule.signals, null, 2)));
      details.append(signals);
    }
    evidence.push(details);
  }
  $("vision-evidence-text").replaceChildren(...evidence);
  const readOnly = state.run.status !== "completed" || state.reviewing;
  $("vision-confirm").disabled = readOnly || current.review === "confirmed";
  $("vision-dismiss").disabled = readOnly || current.review === "dismissed";
}

function paintFindings() {
  const target = $("vision-findings");
  const entries = findings();
  target.replaceChildren();
  target.hidden = !entries.length;
  const ordered = entries.map((entry, index) => ({ entry, index }))
    .sort((left, right) => findingPriority(left.entry) - findingPriority(right.entry));
  for (const { entry, index } of ordered) {
    const kind = kindOf(entry);
    const item = node("li");
    const button = node("button", "vision-finding-button");
    button.type = "button";
    button.dataset.kind = kind;
    button.dataset.finding = String(entry.id);
    button.setAttribute("aria-pressed", String(String(entry.id) === state.findingId));
    const [status, tone] = reviewState(entry.review);
    const pill = node("span", "pill", status);
    pill.dataset.tone = tone;
    button.append(node("span", "vision-finding-number", findingNumber(index)), node("span", "", findingLabel(entry)), pill);
    button.addEventListener("click", () => chooseFinding(entry.id, "list"));
    item.append(button);
    target.append(item);
  }
}

function chooseFinding(id, focusTarget) {
  state.findingId = String(id);
  notice("vision-review-feedback");
  paintBoxes();
  paintFindings();
  paintEvidence();
  const root = $(focusTarget === "list" ? "vision-findings" : "vision-boxes");
  const control = [...root.querySelectorAll("[data-finding]")].find((item) =>
    item.dataset.finding === state.findingId && (focusTarget !== "rule" || item.dataset.source === "rule"),
  );
  control?.focus({ preventScroll: true });
}

function paintProgress(run) {
  const active = activeStatuses.has(run?.status);
  $("vision-progress-wrap").hidden = !active;
  if (!active) return;
  const completed = run?.processed;
  const total = run?.total;
  const progress = $("vision-progress");
  if (Number.isFinite(completed) && Number.isFinite(total) && total > 0) {
    progress.max = total;
    progress.value = Math.max(0, Math.min(total, completed));
    $("vision-progress-label").textContent = `${completed} / ${total} 个区域`;
  } else {
    progress.removeAttribute("value");
    $("vision-progress-label").textContent = run?.status === "queued" ? "等待模型资源" : "模型正在分析图像";
  }
}

function paintRun() {
  const run = state.run;
  const [status, tone] = runStatuses[run?.status] || ["未运行", "neutral"];
  const badge = $("vision-run-badge");
  badge.textContent = status;
  badge.dataset.tone = tone;
  const entries = findings();
  const count = entries.filter((item) => !item.review).length;
  $("vision-review-count").textContent = entries.length ? `${entries.length} 条区域判断 · ${count} 条待复核` : "等待区域判断";
  const empty = $("vision-review-empty");
  empty.hidden = entries.length > 0 || activeStatuses.has(run?.status) || run?.status === "failed";
  notice("vision-run-error", run?.status === "failed" ? run.error || "模型运行失败。可重选模式后运行。" : "", "error");
  if (run?.status === "completed") {
    empty.textContent = "这次运行没有返回区域判断。";
  } else {
    empty.textContent = "选择案例与模式后运行质检。";
  }
  const provenance = [run && modes[run.mode], summaryText(run?.model)].filter(Boolean).join(" · ");
  $("vision-run-source").textContent = provenance;
  $("vision-run-source").hidden = !provenance;
  const history = $("vision-run-history");
  history.replaceChildren(...state.runs.map((item) => {
    const stamp = formatDate(item.created_at);
    const description = [modes[item.mode] || item.mode, runStatuses[item.status]?.[0], stamp].filter(Boolean).join(" · ");
    return new Option(description || String(item.id), String(item.id));
  }));
  $("vision-history").hidden = state.runs.length === 0;
  if (run) history.value = String(run.id);
  paintProgress(run);
  paintFindings();
  paintEvidence();
  paintBoxes();
  paintModelState();
}

function stopRunPoll() {
  clearTimeout(state.timer);
  state.timer = null;
}

function acceptRun(run, { preserveFinding = true } = {}) {
  state.run = run;
  const index = state.runs.findIndex((item) => String(item.id) === String(run.id));
  if (index === -1) state.runs.unshift(run);
  else state.runs[index] = run;
  const entries = findings();
  if (!preserveFinding || !activeFinding()) {
    const first = entries.find((item) => findingPriority(item) === 0)
      || entries.find((item) => findingPriority(item) === 1) || entries[0];
    state.findingId = first ? String(first.id) : null;
  }
  paintRun();
  stopRunPoll();
  if (activeStatuses.has(run.status)) {
    state.timer = setTimeout(() => void loadRun(run.id, { polling: true }), 1600);
  }
}

async function loadRun(id, { polling = false } = {}) {
  const version = ++state.runSequence;
  const caseId = String(state.case?.id);
  stopRunPoll();
  if (!polling) notice("vision-review-feedback", "正在读取运行记录。");
  try {
    const run = await request(pathFor("runs", id));
    if (version !== state.runSequence || caseId !== String(state.case?.id)) return;
    notice("vision-review-feedback");
    acceptRun(run, { preserveFinding: polling });
  } catch (error) {
    if (version !== state.runSequence || caseId !== String(state.case?.id)) return;
    notice("vision-review-feedback", error.message, "error");
    if (polling && activeStatuses.has(state.run?.status)) {
      state.timer = setTimeout(() => void loadRun(id, { polling: true }), 4500);
    }
  }
}

async function selectCase(id) {
  const sequence = ++state.caseSequence;
  state.runSequence += 1;
  stopRunPoll();
  state.case = state.cases.find((item) => String(item.id) === String(id)) || null;
  state.runs = [];
  state.run = null;
  state.findingId = null;
  $("vision-case").value = id;
  notice("vision-review-feedback");
  renderCase();
  paintRun();
  if (!state.case) return;
  try {
    const data = await request(pathFor("cases", id));
    if (sequence !== state.caseSequence) return;
    state.case = data.case || data;
    state.runs = Array.isArray(data.runs) ? data.runs : Array.isArray(state.case.runs) ? state.case.runs : [];
    renderCase();
    paintRun();
    if (state.runs[0]?.id) await loadRun(state.runs[0].id);
  } catch (error) {
    if (sequence === state.caseSequence) notice("vision-feedback", error.message, "error");
  }
}

async function loadCases(preferredId = state.case?.id) {
  const sequence = ++state.casesSequence;
  $("vision-reload-cases").disabled = true;
  try {
    const data = await request("/api/vision/cases");
    if (sequence !== state.casesSequence) return;
    if (!Array.isArray(data.items)) throw new Error("案例列表格式无效。");
    state.cases = data.items;
    updateCaseOptions();
    const current = state.cases.find((item) => String(item.id) === String(preferredId)) || state.cases[0];
    notice("vision-feedback");
    await selectCase(current ? String(current.id) : "");
  } catch (error) {
    if (sequence !== state.casesSequence) return;
    if (!state.cases.length) updateCaseOptions();
    notice("vision-feedback", error.message, "error");
  } finally {
    if (sequence === state.casesSequence) $("vision-reload-cases").disabled = false;
  }
}

$("vision-reload-cases").addEventListener("click", () => {
  void loadVisionHealth();
  void loadCases();
});
$("vision-case").addEventListener("change", (event) => {
  notice("vision-feedback");
  void selectCase(event.target.value);
});
$("vision-run-history").addEventListener("change", (event) => void loadRun(event.target.value));
$("vision-show-clear").addEventListener("change", paintBoxes);

$("vision-run-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("vision-start").disabled) return;
  const id = state.case.id;
  const sequence = state.caseSequence;
  state.starting = true;
  paintModelState();
  notice("vision-feedback");
  try {
    const run = await request(`${pathFor("cases", id)}/runs`, { body: { mode: $("vision-mode").value } });
    if (sequence !== state.caseSequence) return;
    state.runSequence += 1;
    notice("vision-review-feedback");
    acceptRun(run, { preserveFinding: false });
  } catch (error) {
    if (sequence === state.caseSequence) notice("vision-feedback", error.message, "error");
  } finally {
    state.starting = false;
    paintModelState();
  }
});

async function reviewFinding(review) {
  const finding = activeFinding();
  const runId = state.run?.id;
  if (!finding || !runId || state.run.status !== "completed" || state.reviewing || finding.review === review) return;
  state.reviewing = true;
  notice("vision-review-feedback");
  paintEvidence();
  try {
    const run = await request(`${pathFor("runs", runId)}/findings/${encodeURIComponent(finding.id)}`, {
      method: "PATCH", body: { review },
    });
    if (String(state.run?.id) !== String(runId)) return;
    acceptRun(run);
    notice("vision-review-feedback", review === "confirmed" ? "已保存确认记录。" : "已保存排除记录。");
  } catch (error) {
    if (String(state.run?.id) === String(runId)) notice("vision-review-feedback", error.message, "error");
  } finally {
    state.reviewing = false;
    paintEvidence();
  }
}

$("vision-confirm").addEventListener("click", () => void reviewFinding("confirmed"));
$("vision-dismiss").addEventListener("click", () => void reviewFinding("dismissed"));
document.addEventListener("vision:case-published", (event) => {
  void loadCases(event.detail?.id);
});

const evaluationColumns = [
  { label: "明确检出", names: ["defect_tp"], count: true },
  { label: "误报", names: ["defect_fp"], count: true },
  { label: "未明确检出", names: ["defect_fn"], count: true },
  { label: "建议复核", names: ["manual_candidates"], count: true },
  { label: "其中不确定", names: ["reviews"], count: true },
  { label: "异常召回率", names: ["defect_recall", "recall"] },
];

function modeMetrics(data) {
  const candidate = data.modes || data.methods || data.summary?.modes || data.metrics?.modes || data.summary || {};
  const entries = Array.isArray(candidate)
    ? candidate.map((item) => [item?.mode, item?.metrics || item])
    : Object.entries(candidate).map(([key, value]) => [key, value?.metrics || value]);
  return entries
    .filter(([key, scores]) => Object.hasOwn(evaluationModes, key) && scores && typeof scores === "object")
    .map(([key, scores]) => [key, {
      ...scores,
      defect_tp: scores.defect_micro?.tp,
      defect_fp: scores.defect_micro?.fp,
      defect_fn: scores.defect_micro?.fn,
      defect_recall: scores.defect_micro?.recall ?? scores.defect_recall,
    }]);
}

function scoresFor(scores, names) {
  return names.map((name) => scores[name]).find((value) => typeof value === "number" && Number.isFinite(value));
}

function summaryTable(entries) {
  const selected = evaluationColumns.filter((column) => entries.some(([, value]) => scoresFor(value, column.names) !== undefined));
  const container = node("div", "vision-evaluation-table");
  if (!selected.length) return null;
  const table = node("table");
  const head = node("thead");
  const row = node("tr");
  for (const title of ["质检输入", ...selected.map((column) => column.label)]) {
    const label = node("th", "", title);
    label.scope = "col";
    row.append(label);
  }
  head.append(row);
  const body = node("tbody");
  for (const [mode, scores] of entries) {
    const item = node("tr");
    const modeHeading = node("th", "", evaluationModes[mode]);
    modeHeading.scope = "row";
    item.append(modeHeading);
    for (const column of selected) {
      const value = scoresFor(scores, column.names);
      const text = value === undefined ? "—" : column.count ? String(value)
        : value >= 0 && value <= 1 ? `${(100 * value).toFixed(1)}%` : value.toFixed(2);
      item.append(node("td", "", text));
    }
    body.append(item);
  }
  table.append(head, body);
  container.append(table);
  return container;
}

function evaluationFiles(data) {
  const list = node("ul", "downloads");
  const files = Array.isArray(data.files)
    ? data.files.filter((name) => typeof name === "string").map((name) => [name, pathFor("evaluation/files", name)])
    : Object.entries(data.files || {});
  for (const [filename, value] of files) {
    const url = safeUrl(typeof value === "string" ? value : value?.url);
    if (!url) continue;
    const item = node("li");
    const link = node("a", "", filename);
    link.href = url;
    link.download = filename;
    item.append(link);
    list.append(item);
  }
  return list;
}

function renderEvaluation(data) {
  const panel = $("vision-evaluation-content");
  panel.replaceChildren();
  if (!data.available) {
    panel.append(node("p", "muted", data.message || "暂无可核对的视觉质检评估记录。"));
    return;
  }
  const metadata = node("div", "vision-evaluation-summary");
  metadata.append(node("h3", "", data.title || "固定区域对照"));
  if (data.benchmark_scope) {
    metadata.append(node("p", "muted", "同一批遥感裁片用于所有对照。缺陷标签来自程序注入，适用于受控校准。"));
  }
  if (Array.isArray(data.evaluated_case_ids)) {
    const total = Number.isFinite(data.dataset?.case_count) ? ` / ${data.dataset.case_count}` : "";
    metadata.append(node("p", "muted", `本次评估 ${data.evaluated_case_ids.length}${total} 例`));
  }
  if (data.review_counting) {
    metadata.append(node("p", "vision-tabular-note", "已知缺陷被判为不确定时计入未明确检出，同时列入建议复核。错判缺陷类型同时计入误报和未明确检出。"));
  }
  panel.append(metadata);
  const table = summaryTable(modeMetrics(data));
  if (table) panel.append(table);
  const files = evaluationFiles(data);
  if (files.children.length) panel.append(files);
  const record = node("details", "report-raw");
  record.append(node("summary", "", "查看评估记录 JSON"), node("pre", "", JSON.stringify(data, null, 2)));
  panel.append(record);
}

async function loadEvaluation() {
  try {
    renderEvaluation(await request("/api/vision/evaluation"));
  } catch (error) {
    const message = node("p", "feedback", error.message);
    message.dataset.tone = "error";
    $("vision-evaluation-content").replaceChildren(message);
  }
}

void loadVisionHealth();
void loadCases(new URLSearchParams(location.search).get("case") || undefined);
void loadEvaluation();
