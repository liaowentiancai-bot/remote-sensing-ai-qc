const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN");
const statusDefinitions = {
  ready: ["可提交", "good"], valid: ["可提交", "good"], passed: ["可提交", "good"],
  review: ["需复核", "warn"], needs_review: ["需复核", "warn"], warning: ["需复核", "warn"],
  blocked: ["未通过", "error"], rejected: ["未通过", "error"], invalid: ["未通过", "error"],
  pending: ["等待预检", "neutral"], unchecked: ["等待预检", "neutral"],
  queued: ["排队中", "neutral"], running: ["处理中", "progress"],
  succeeded: ["已完成", "good"], failed: ["失败", "error"],
};
const readyStatuses = new Set(["ready", "valid", "passed"]);
const reviewStatuses = new Set(["review", "needs_review", "warning"]);
const activeStatuses = new Set(["queued", "running"]);
const sourceNames = {
  upload: "上传影像", uploaded: "上传影像", geotiff: "上传 GeoTIFF",
  demo: "演示数据", synthetic: "合成样例", fixture: "合成样例", sample: "样例数据",
  real: "实景数据", wv3: "WorldView-3",
};
const previewNames = {
  preview: "输入预览", comparison: "输入对照", input: "输入预览",
  pan: "PAN", ms: "MS", lms: "LMS", fused: "融合结果", fusion: "融合结果",
};
const guidanceNames = { raw_pan: "原始 PAN 引导", sobel: "Sobel 梯度引导" };
const state = {
  scenes: [], jobs: [], selected: new Set(), activeScene: null, previewMode: "",
  activeJob: null, jobDetail: null, health: null, sceneRequest: 0, jobRequest: 0, detailRequest: 0,
  submitting: false, pendingBatch: null, evaluation: null,
};

function node(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  return element;
}

function feedback(target, text = "", tone = "info") {
  if (typeof target === "string") target = $(target);
  target.textContent = text;
  target.dataset.tone = tone;
  target.hidden = !text;
}

function normalized(value) {
  return String(value || "").trim().toLowerCase();
}

function applyStatus(element, value, fallback = "未知状态") {
  const key = normalized(value);
  const [name, tone] = statusDefinitions[key] || [value || fallback, "neutral"];
  element.dataset.tone = tone;
  element.textContent = name;
  return element;
}

function tag(status) {
  return applyStatus(node("span", "pill"), status);
}

function sourceLabel(value) {
  return sourceNames[normalized(value)] || (typeof value === "string" && value ? value : "来源未提供");
}

function safeUrl(value) {
  if (typeof value !== "string" || !value) return null;
  try {
    const url = new URL(value, location.href);
    if (url.origin === location.origin && ["http:", "https:"].includes(url.protocol) && !url.username && !url.password) {
      return url.href;
    }
  } catch {
    // Invalid links are omitted from the UI.
  }
  return null;
}

function routeFor(collection, id) {
  return `/api/${collection}/${encodeURIComponent(id)}`;
}

function errorMessage(content, status) {
  const detail = content?.error?.message || content?.message || content?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && typeof detail[0]?.msg === "string") return detail[0].msg;
  return `服务请求失败（HTTP ${status}）。`;
}

async function request(path, { body, method = body === undefined ? "GET" : "POST", key, timeout = 25000 } = {}) {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), timeout);
  const headers = { Accept: "application/json" };
  if (body !== undefined && !(body instanceof FormData)) headers["Content-Type"] = "application/json";
  if (key) headers["Idempotency-Key"] = key;
  let response;
  let content;
  try {
    response = await fetch(path, {
      method, headers, cache: "no-store", signal: abort.signal,
      body: body instanceof FormData ? body : JSON.stringify(body),
    });
    content = await response.json().catch(() => null);
  } catch (error) {
    if (error.name === "AbortError") throw new Error("等待服务响应超时，请重试。");
    throw new Error("无法连接工作台服务。请检查连接后刷新。");
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) throw new Error(errorMessage(content, response.status));
  if (!content || typeof content !== "object") throw new Error("服务返回了无法读取的内容。");
  return content;
}

function uuid() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const value = [...bytes].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${value.slice(0, 8)}-${value.slice(8, 12)}-${value.slice(12, 16)}-${value.slice(16, 20)}-${value.slice(20)}`;
}

function inputStatus(scene) {
  return normalized(scene?.status || scene?.preflight?.status);
}

function isReady(scene) {
  return readyStatuses.has(inputStatus(scene));
}

function eligibleSceneIds() {
  return new Set(state.scenes.filter(isReady).map((scene) => String(scene.id)));
}

function nameOf(scene) {
  return scene.name || String(scene.id);
}

function activeScene() {
  return state.scenes.find((scene) => String(scene.id) === state.activeScene);
}

function visibleScenes() {
  const search = $("scene-search").value.trim().toLowerCase();
  const filter = $("scene-filter").value;
  return state.scenes.filter((scene) => {
    const status = inputStatus(scene);
    if (filter === "ready" && !isReady(scene)) return false;
    if (filter === "review" && !reviewStatuses.has(status)) return false;
    if (filter === "blocked" && (isReady(scene) || reviewStatuses.has(status))) return false;
    const searchable = [nameOf(scene), scene.source, sourceLabel(scene.source)].join(" ").toLowerCase();
    return !search || searchable.includes(search);
  });
}

function renderSelection() {
  const selected = state.selected.size;
  const available = visibleScenes().filter(isReady);
  const selectAll = $("select-ready");
  const visibleSelected = available.filter((scene) => state.selected.has(String(scene.id))).length;
  selectAll.disabled = available.length === 0;
  selectAll.checked = Boolean(available.length && visibleSelected === available.length);
  selectAll.indeterminate = visibleSelected > 0 && visibleSelected < available.length;
  for (const input of $("scene-list").querySelectorAll("input[data-scene]")) {
    input.checked = state.selected.has(input.dataset.scene);
  }
  const modelReady = state.health?.model_ready === true;
  $("submit-batch").disabled = !selected || selected > 20 || !modelReady || state.submitting;
  const modelState = selected > 20 ? " · 每批最多 20 景"
    : state.health?.model_ready === false ? " · 模型权重未加载" : !modelReady ? " · 等待模型状态" : "";
  $("batch-selection").textContent = selected ? `已选择 ${number.format(selected)} 景${modelState}` : `未选择影像${modelState}`;
}

function renderSceneList() {
  const list = $("scene-list");
  const scenes = visibleScenes();
  $("library-summary").textContent = scenes.length === state.scenes.length
    ? `共 ${number.format(scenes.length)} 景`
    : `显示 ${number.format(scenes.length)} / ${number.format(state.scenes.length)} 景`;
  list.replaceChildren();
  if (!scenes.length) {
    const message = state.scenes.length ? "当前筛选条件没有匹配影像。" : "尚无影像。使用上方“导入影像”添加同景文件。";
    list.append(node("li", "empty-block", message));
  }
  for (const scene of scenes) {
    const id = String(scene.id);
    const row = node("li", "scene-row");
    row.dataset.scene = id;
    row.dataset.current = String(id === state.activeScene);
    const check = node("input");
    check.type = "checkbox";
    check.dataset.scene = id;
    check.disabled = !isReady(scene);
    check.setAttribute("aria-label", `选择 ${nameOf(scene)}`);
    const open = node("button", "scene-link");
    open.type = "button";
    open.setAttribute("aria-pressed", row.dataset.current);
    const identity = node("span");
    identity.append(node("strong", "", nameOf(scene)), node("small", "", sourceLabel(scene.source)));
    open.append(identity, tag(inputStatus(scene)));
    check.addEventListener("change", () => {
      if (check.checked) state.selected.add(id);
      else state.selected.delete(id);
      renderSelection();
    });
    open.addEventListener("click", () => selectScene(id));
    row.append(check, open);
    list.append(row);
  }
  renderSelection();
}

function selectScene(id) {
  if (state.activeScene !== id) state.previewMode = "";
  state.activeScene = id;
  for (const row of $("scene-list").querySelectorAll("[data-current]")) {
    row.dataset.current = String(row.dataset.scene === id);
    row.querySelector("button").setAttribute("aria-pressed", row.dataset.current);
  }
  renderScene();
}

function present(value) {
  if (typeof value === "string") return value.trim();
  if (typeof value === "number" && Number.isFinite(value)) return number.format(value);
  if (Array.isArray(value) && value.length) return value.map(present).filter(Boolean).join(" × ");
  return "";
}

function dimension(source) {
  if (!source) return "";
  return present(source.shape || source.size || (source.width && source.height ? [source.width, source.height] : ""));
}

function pairs(values) {
  const list = node("dl", "data-pairs");
  for (const [label, value] of values) {
    const text = present(value);
    if (!text) continue;
    const pair = node("div");
    pair.append(node("dt", "", label), node("dd", "", text));
    list.append(pair);
  }
  return list;
}

function findingList(findings) {
  const list = node("ul", "findings");
  for (const finding of findings) {
    const severity = normalized(finding?.severity || finding?.level);
    const tone = ["error", "fail", "fatal", "blocked"].includes(severity) ? "error"
      : ["review", "warn", "warning"].includes(severity) ? "warn" : "neutral";
    const message = typeof finding === "string" ? finding : finding?.message || finding?.detail || finding?.code;
    if (!message) continue;
    const item = node("li", "finding");
    item.dataset.tone = tone;
    const level = severity ? { error: "未通过", warn: "需复核", neutral: "预检记录" }[tone] : "";
    const label = [level, finding?.code].filter(Boolean).join(" · ");
    if (label) item.append(node("strong", "", label));
    item.append(node("span", "", message));
    list.append(item);
  }
  return list;
}

function preflight(scene) {
  const target = $("preflight-content");
  applyStatus($("preflight-status"), inputStatus(scene), "未选择");
  target.replaceChildren();
  if (!scene) {
    target.append(node("p", "muted", "选择影像后查看坐标、波段和预检发现。"));
    return;
  }
  const check = scene.preflight || {};
  const pan = check.pan || scene.pan || scene.metadata?.pan;
  const ms = check.ms || scene.ms || scene.metadata?.ms;
  const metadata = pairs([
    ["坐标参考", check.crs || pan?.crs || scene.crs],
    ["PAN 尺寸", dimension(pan)],
    ["MS 尺寸", dimension(ms)],
    ["MS 波段", ms?.band_count ?? ms?.count ?? ms?.bands ?? check.ms_bands],
    ["分辨率比例", check.resolution_ratio_ms_to_pan ?? check.scale_ratio],
    ["参考类型", check.coordinate_kind === "engineering" ? "工程坐标" : check.coordinate_kind === "geographic_reference" ? "地理参考" : ""],
    ["PAN 覆盖比例", percent(check.overlap?.pan_fraction)],
    ["配准采样窗口", Array.isArray(check.alignment?.samples) ? check.alignment.samples.length : ""],
    ["来源", sourceLabel(scene.source)],
  ]);
  if (metadata.children.length) target.append(metadata);
  const notices = Array.isArray(scene.findings) && scene.findings.length ? scene.findings : check.findings;
  if (Array.isArray(notices) && notices.length) target.append(findingList(notices));
  else if (isReady(scene)) target.append(node("p", "muted", "预检通过，可选入批次。"));
  else target.append(node("p", "muted", "服务未提供预检发现。"));
}

function imageOptions(scene) {
  const options = [];
  if (!scene) return options;
  const sources = scene.previews || {};
  for (const [key, item] of Object.entries(sources)) {
    const url = safeUrl(typeof item === "string" ? item : item?.url);
    if (url) options.push({ key, url, label: previewNames[key] || item?.label || key });
  }
  const url = safeUrl(scene.preview_url || (scene.preview_available === true ? `${routeFor("scenes", scene.id)}/preview` : ""));
  if (url && !options.some((item) => item.url === url)) options.unshift({ key: "preview", url, label: "PAN 输入预览" });
  return options;
}

function openImage(src, label, title) {
  const image = $("scene-image");
  const placeholder = $("viewport-placeholder");
  const caption = $("viewport-caption");
  const newWindow = $("preview-open");
  image.hidden = true;
  placeholder.hidden = false;
  caption.hidden = true;
  newWindow.hidden = true;
  image.onload = null;
  image.onerror = null;
  $("preview-placeholder-title").textContent = src ? "正在载入预览" : title ? "此景暂无可用预览" : "等待影像预览";
  $("preview-placeholder-note").textContent = src ? title : title ? "仍可查看预检结果并处理影像。" : "选择一景查看可用的真实图像";
  if (!src) {
    image.removeAttribute("src");
    return;
  }
  image.alt = `${title} · ${label}`;
  image.onload = () => {
    image.hidden = false;
    placeholder.hidden = true;
    caption.textContent = label;
    caption.hidden = false;
    newWindow.href = src;
    newWindow.hidden = false;
  };
  image.onerror = () => {
    $("preview-placeholder-title").textContent = "预览暂无法读取";
    $("preview-placeholder-note").textContent = "请刷新影像列表后重试。";
  };
  image.src = src;
  if (image.complete && image.naturalWidth) image.onload();
}

function renderScene() {
  const scene = activeScene();
  $("viewer-heading").textContent = scene ? nameOf(scene) : "影像预览";
  $("viewer-meta").textContent = scene ? sourceLabel(scene.source) : "从影像列表选择一景";
  $("viewer-provenance").textContent = scene ? "预览图 · 几何与波段以 GeoTIFF 和预检记录为准" : "预览保留影像来源";
  const options = imageOptions(scene);
  const selected = options.find((item) => item.key === state.previewMode) || options[0];
  state.previewMode = selected?.key || "";
  const modes = $("preview-modes");
  modes.replaceChildren();
  modes.hidden = options.length < 2;
  for (const option of options) {
    const control = node("button", "", option.label);
    control.type = "button";
    control.setAttribute("aria-pressed", String(option.key === state.previewMode));
    control.addEventListener("click", () => {
      state.previewMode = option.key;
      for (const button of modes.children) button.setAttribute("aria-pressed", String(button === control));
      openImage(option.url, option.label, nameOf(scene));
    });
    modes.append(control);
  }
  openImage(selected?.url, selected?.label, scene ? nameOf(scene) : "");
  preflight(scene);
}

async function loadScenes(preferredId) {
  const currentRequest = ++state.sceneRequest;
  const refresh = $("reload-scenes");
  refresh.disabled = true;
  try {
    const data = await request("/api/scenes");
    if (currentRequest !== state.sceneRequest) return;
    if (!Array.isArray(data.items)) throw new Error("影像列表格式无效。");
    state.scenes = data.items;
    const eligible = eligibleSceneIds();
    state.selected = new Set([...state.selected].filter((id) => eligible.has(id)));
    const requested = preferredId === undefined ? state.activeScene : String(preferredId);
    const found = state.scenes.find((scene) => String(scene.id) === requested);
    const next = found || state.scenes.find((scene) => scene.preview_url || scene.previews) || state.scenes[0];
    const active = next ? String(next.id) : null;
    if (state.activeScene !== active) state.previewMode = "";
    state.activeScene = active;
    $("stat-scenes").textContent = number.format(state.scenes.length);
    $("stat-ready").textContent = number.format(eligible.size);
    feedback("scenes-feedback");
    renderSceneList();
    renderScene();
  } catch (error) {
    if (currentRequest === state.sceneRequest) {
      if (!state.scenes.length) $("library-summary").textContent = "暂未读取影像";
      feedback("scenes-feedback", error.message, "error");
    }
  } finally {
    if (currentRequest === state.sceneRequest) refresh.disabled = false;
  }
}

$("scene-search").addEventListener("input", renderSceneList);
$("scene-filter").addEventListener("change", renderSceneList);
$("select-ready").addEventListener("change", (event) => {
  for (const scene of visibleScenes().filter(isReady)) {
    const id = String(scene.id);
    if (event.target.checked) state.selected.add(id);
    else state.selected.delete(id);
  }
  renderSelection();
});
$("reload-scenes").addEventListener("click", () => void loadScenes());

function formatBytes(value) {
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KiB`;
  return `${(value / 1024 ** 2).toFixed(1)} MiB`;
}

for (const [id, target, empty] of [
  ["pan-file", "pan-meta", "选择单波段 GeoTIFF"], ["ms-file", "ms-meta", "选择多波段 GeoTIFF"],
]) {
  $(id).addEventListener("change", () => {
    const file = $(id).files[0];
    $(target).textContent = file ? `${file.name} · ${formatBytes(file.size)}` : empty;
  });
}

const importer = $("upload-dialog");
$("open-upload").addEventListener("click", () => {
  feedback("upload-feedback");
  importer.showModal();
});
$("close-upload").addEventListener("click", () => importer.close());

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = $("submit-upload");
  if (submit.disabled) return;
  const body = new FormData(form);
  const name = body.get("name").trim();
  if (!name) return feedback("upload-feedback", "请填写景名。", "error");
  if (![body.get("pan"), body.get("ms")].every((file) => file?.size && /\.tiff?$/i.test(file.name))) {
    return feedback("upload-feedback", "请为 PAN 和 MS 各选择一份 GeoTIFF。", "error");
  }
  body.set("name", name);
  submit.disabled = true;
  submit.textContent = "正在导入…";
  feedback("upload-feedback", "正在上传影像并运行预检。");
  try {
    const result = await request("/api/scenes", { body, timeout: 180000 });
    form.reset();
    $("pan-meta").textContent = "选择单波段 GeoTIFF";
    $("ms-meta").textContent = "选择多波段 GeoTIFF";
    if (importer.open) importer.close();
    await loadScenes(result.id ?? result.scene?.id);
    feedback("scenes-feedback", `${name} 已导入。预检结果显示在右侧。`);
  } catch (error) {
    feedback("upload-feedback", error.message, "error");
  } finally {
    submit.disabled = false;
    submit.textContent = "导入并预检";
  }
});

function validParameters(tile, overlap) {
  return Number.isInteger(tile) && tile >= 64 && tile <= 1024
    && Number.isInteger(overlap) && overlap >= 0 && overlap <= 128 && overlap * 2 < tile;
}

function batchParameters() {
  const tileSize = Number($("tile-size").value);
  const overlap = Number($("overlap").value);
  if (!validParameters(tileSize, overlap)) {
    throw new Error("分块边长须在 64–1024 像素之间。重叠宽度最多 128 像素，且小于分块边长的一半。");
  }
  return { tile_size: tileSize, overlap };
}

$("batch-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("submit-batch").disabled) return;
  let body;
  try {
    body = { scene_ids: [...state.selected].sort(), ...batchParameters() };
  } catch (error) {
    return feedback("batch-feedback", error.message, "error");
  }
  const signature = JSON.stringify(body);
  if (state.pendingBatch?.signature !== signature) state.pendingBatch = { signature, key: uuid() };
  state.submitting = true;
  renderSelection();
  $("submit-batch").textContent = "正在提交…";
  feedback("batch-feedback", "正在提交所选影像。");
  try {
    const response = await request("/api/jobs", { body, key: state.pendingBatch.key });
    state.pendingBatch = null;
    for (const id of body.scene_ids) state.selected.delete(id);
    const created = Array.isArray(response.items) ? response.items : [];
    feedback("batch-feedback", `已提交 ${number.format(created.length)} 项处理任务。可在下方查看进度。`);
    await loadJobs();
    if (created[0]?.id) void loadJobDetail(created[0].id);
  } catch (error) {
    feedback("batch-feedback", error.message, "error");
  } finally {
    state.submitting = false;
    $("submit-batch").textContent = "提交处理";
    renderSelection();
  }
});

const ruleAll = "选择全部通过预检的影像";
const ruleChecked = "选择当前勾选的影像";
for (const button of $("agent-examples").querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    $("agent-message").value = button.dataset.prompt;
    $("agent-message").focus();
  });
}

$("agent-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const control = $("generate-plan");
  const message = $("agent-message").value.trim();
  if (!message || control.disabled) return;
  const rules = state.health?.agent_mode === "rules";
  const targetIds = rules && message === ruleAll ? [] : [...state.selected];
  if (targetIds.length > 20) return feedback("agent-feedback", "每次最多处理 20 景。请缩小选中范围。", "error");
  if (rules && message === ruleChecked && !targetIds.length) {
    return feedback("agent-feedback", "请先在影像列表勾选至少一景可提交影像。", "error");
  }
  control.disabled = true;
  $("agent-plan").hidden = true;
  feedback("agent-feedback", "正在检查候选影像。");
  try {
    const response = await request("/api/agent/plan", { body: { message, scene_ids: targetIds }, timeout: 45000 });
    feedback("agent-feedback");
    const panel = $("agent-plan");
    panel.replaceChildren(node("p", "", response.message || "服务未提供任务草稿。"));
    panel.hidden = false;
    const allowed = eligibleSceneIds();
    const ids = Array.isArray(response.scene_ids) ? response.scene_ids.map(String) : [];
    const tile = Number(response.tile_size);
    const overlap = Number(response.overlap);
    if (response.available && ids.length && ids.length <= 20 && new Set(ids).size === ids.length
        && ids.every((id) => allowed.has(id)) && validParameters(tile, overlap)) {
      const sceneNames = ids.map((id) => nameOf(state.scenes.find((scene) => String(scene.id) === id)));
      panel.append(node("p", "muted", `${sceneNames.join("、")} · 分块 ${tile} px · 重叠 ${overlap} px`));
      const apply = node("button", "button secondary compact", "应用到批次");
      apply.type = "button";
      apply.addEventListener("click", () => {
        if (!ids.every((id) => eligibleSceneIds().has(id))) {
          return feedback("agent-feedback", "影像的预检状态已变化。请重新生成草稿。", "error");
        }
        state.selected = new Set(ids);
        $("tile-size").value = tile;
        $("overlap").value = overlap;
        renderSelection();
        feedback("batch-feedback", "已应用草稿。核对影像和参数后提交。");
        if (!$("submit-batch").disabled) $("submit-batch").focus();
      });
      panel.append(apply);
    }
  } catch (error) {
    feedback("agent-feedback", error.message, "error");
  } finally {
    control.disabled = state.health?.agent_ready === false;
  }
});

function jobName(job) {
  return job.scene_name || state.scenes.find((scene) => String(scene.id) === String(job.scene_id))?.name || `影像 ${job.scene_id}`;
}

function jobProgress(job) {
  const value = typeof job.progress === "number" && Number.isFinite(job.progress)
    ? Math.max(0, Math.min(1, job.progress)) : null;
  const progress = node("span", "jobs-progress");
  if (value === null) return node("span", "muted", "—");
  const control = node("progress");
  control.max = 1;
  control.value = value;
  control.setAttribute("aria-label", `${jobName(job)}任务进度`);
  progress.append(control, node("span", "", `${Math.round(value * 100)}%`));
  return progress;
}

function renderJobs() {
  const table = $("jobs-table");
  const focused = document.activeElement?.closest?.("#jobs-table [data-job]")?.dataset.job;
  table.replaceChildren();
  $("jobs-empty").hidden = Boolean(state.jobs.length);
  $("stat-processing").textContent = number.format(state.jobs.filter((job) => activeStatuses.has(job.status)).length);
  for (const job of state.jobs) {
    const row = node("tr");
    row.dataset.job = String(job.id);
    row.dataset.current = String(String(job.id) === state.activeJob);
    const title = node("td");
    title.append(node("strong", "", jobName(job)));
    const status = node("td");
    status.append(tag(job.status));
    const progress = node("td");
    progress.append(jobProgress(job));
    const action = node("td");
    const open = node("button", "button quiet compact", "查看详情");
    open.type = "button";
    open.setAttribute("aria-label", `查看 ${jobName(job)} 任务详情`);
    open.addEventListener("click", () => void loadJobDetail(job.id));
    action.append(open);
    row.append(title, status, progress, action);
    table.append(row);
    if (focused === row.dataset.job) open.focus({ preventScroll: true });
  }
}

async function loadJobs({ quiet = false } = {}) {
  const id = ++state.jobRequest;
  if (!quiet) $("reload-jobs").disabled = true;
  try {
    const data = await request("/api/jobs");
    if (id !== state.jobRequest) return;
    if (!Array.isArray(data.items)) throw new Error("任务列表格式无效。");
    state.jobs = data.items;
    renderJobs();
    feedback("jobs-feedback");
    const current = state.jobs.find((job) => String(job.id) === state.activeJob);
    const active = state.jobDetail;
    if (current && active && (active.status !== current.status || active.progress !== current.progress)) {
      void loadJobDetail(state.activeJob, { quiet: true });
    }
  } catch (error) {
    if (id === state.jobRequest) feedback("jobs-feedback", error.message, "error");
  } finally {
    if (id === state.jobRequest) $("reload-jobs").disabled = false;
  }
}

const fileLabels = {
  "fused.tif": "下载融合 GeoTIFF", "report.json": "质检报告 JSON",
  "preview.png": "查看对照图", "metrics.csv": "逐样本指标 CSV", "metrics.json": "实验摘要 JSON",
};

function artifactUrl(artifact) {
  return safeUrl(typeof artifact === "string" ? artifact : artifact?.url);
}

function fileLinks(mapping, className = "file-links") {
  const list = node("ul", className);
  for (const [filename, artifact] of Object.entries(mapping || {})) {
    const url = artifactUrl(artifact);
    if (!url) continue;
    const item = node("li");
    const link = node("a", "", fileLabels[filename] || filename);
    link.href = url;
    if (filename.toLowerCase().endsWith(".png")) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    } else {
      link.download = filename;
    }
    item.append(link);
    list.append(item);
  }
  return list;
}

function shortHash(value) {
  return typeof value === "string" ? value.slice(0, 12) : "";
}

function percent(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "";
}

function metric(value, decimals = 2, unit = "") {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(decimals)}${unit}` : "";
}

function rawReport(content, label) {
  const details = node("details", "report-raw");
  details.append(node("summary", "", label), node("pre", "", JSON.stringify(content, null, 2)));
  return details;
}

function comparisonFigure(url, alt, caption, className) {
  const figure = node("figure", className);
  const image = node("img");
  image.alt = alt;
  image.loading = "lazy";
  image.src = url;
  image.addEventListener("error", () => {
    figure.replaceChildren(node("p", "muted", "预览暂无法读取。"));
  });
  figure.append(image, node("figcaption", "", caption));
  return figure;
}

function reportEvidence(report) {
  const display = node("div", "report-evidence");
  const processing = report.processing || {};
  const spectral = report.spectral_diagnostic || {};
  const stitching = report.stitching_diagnostic || {};
  const qa = pairs([
    ["有效像素比例", percent(processing.valid_fraction)],
    ["处理分块", processing.processed_tiles],
    ["原 MS 网格平均光谱角", metric(spectral.mean_sam_degrees, 3, "°")],
    ["原 MS 网格有效像素", spectral.valid_native_ms_pixels],
    ["拼接采样数", Array.isArray(stitching.samples) ? stitching.samples.length : ""],
    ["输出坐标参考", report.output?.crs || report.preflight?.pan?.crs || report.pan?.crs],
    ["参考类型", report.coordinate_kind === "engineering" ? "工程坐标" : report.coordinate_kind === "geographic_reference" ? "地理参考" : ""],
  ]);
  if (qa.children.length) display.append(node("h4", "", "质检指标"), qa);
  const findings = [...(report.preflight?.findings || []), ...(report.findings || [])];
  if (findings.length) display.append(node("h4", "", "质检发现"), findingList(findings));
  display.append(rawReport(report, "展开完整报告"));
  return display;
}

function explanation(job) {
  const container = node("div", "explanation-form");
  const control = node("button", "button secondary compact", "汇总报告证据");
  control.type = "button";
  const result = node("div", "qa-explanation");
  result.setAttribute("role", "status");
  control.addEventListener("click", async () => {
    control.disabled = true;
    result.replaceChildren(node("p", "muted", "正在读取证据…"));
    try {
      const data = await request("/api/agent/explain", {
        body: { job_id: String(job.id), message: "汇总这个任务的质检结果" },
      });
      result.replaceChildren(node("p", "muted", data.message || "服务未提供解释。"));
      if (Array.isArray(data.evidence) && data.evidence.length) result.append(findingList(data.evidence));
    } catch (error) {
      result.replaceChildren(node("p", "feedback", error.message));
      result.firstChild.dataset.tone = "error";
    } finally {
      control.disabled = false;
    }
  });
  container.append(control, result);
  return container;
}

function renderJobDetail(job) {
  const target = $("job-detail-content");
  applyStatus($("job-detail-status"), job.status);
  target.replaceChildren(node("h4", "", jobName(job)));
  const meta = pairs([
    ["任务编号", shortHash(String(job.id))], ["权重 SHA-256", shortHash(job.model_sha256)],
    ["分块边长（px）", job.tile_size], ["重叠宽度（px）", job.overlap], ["归一化尺度", job.scale],
  ]);
  if (meta.children.length) target.append(meta);
  if (job.error) {
    const message = node("p", "feedback", job.error);
    message.dataset.tone = job.status === "review" ? "warn" : "error";
    target.append(message);
  }
  const image = artifactUrl(job.artifacts?.["preview.png"]);
  if (image) target.append(comparisonFigure(image, `${jobName(job)} 的融合对照图`, "任务产物 · 融合处理对照", "job-preview"));
  const files = fileLinks(job.artifacts);
  if (files.children.length) target.append(node("h4", "", "产物"), files);
  if (job.report && typeof job.report === "object") target.append(reportEvidence(job.report), explanation(job));
  if (job.status === "succeeded" && job.artifacts?.["fused.tif"]) {
    const transfer = node("button", "button secondary compact vision-transfer", "送去视觉复核");
    transfer.type = "button";
    transfer.addEventListener("click", async () => {
      transfer.disabled = true;
      try {
        const result = await request(`/api/vision/cases/from-job/${encodeURIComponent(job.id)}`, { method: "POST" });
        document.dispatchEvent(new CustomEvent("vision:case-published", { detail: result.case || result }));
        if (location.hash === "#vision") $("vision").scrollIntoView({ block: "start" });
        else location.hash = "vision";
      } catch (error) {
        feedback("job-detail-feedback", error.message, "error");
      } finally {
        transfer.disabled = false;
      }
    });
    target.append(transfer);
  }
  if (job.status === "failed") {
    const retry = node("button", "button secondary compact", "重新排队");
    retry.type = "button";
    retry.disabled = state.health?.model_ready !== true;
    retry.addEventListener("click", async () => {
      retry.disabled = true;
      feedback("job-detail-feedback");
      try {
        await request(`${routeFor("jobs", job.id)}/retry`, { method: "POST" });
        await loadJobs();
        await loadJobDetail(job.id);
        feedback("job-detail-feedback", "任务已重新排队。");
      } catch (error) {
        feedback("job-detail-feedback", error.message, "error");
        retry.disabled = false;
      }
    });
    target.append(retry);
  }
  if (activeStatuses.has(job.status)) target.append(node("p", "muted", "任务完成后将显示质检证据和产物。"));
}

async function loadJobDetail(jobId, { quiet = false } = {}) {
  const id = String(jobId);
  const requestId = ++state.detailRequest;
  if (state.activeJob !== id) state.jobDetail = null;
  state.activeJob = id;
  for (const row of $("jobs-table").querySelectorAll("[data-job]")) row.dataset.current = String(row.dataset.job === id);
  if (!quiet) feedback("job-detail-feedback", "正在读取任务详情。");
  try {
    const job = await request(routeFor("jobs", id));
    if (requestId !== state.detailRequest) return;
    state.jobDetail = job;
    renderJobDetail(job);
    feedback("job-detail-feedback");
  } catch (error) {
    if (requestId === state.detailRequest) feedback("job-detail-feedback", error.message, "error");
  }
}

$("reload-jobs").addEventListener("click", () => void loadJobs());

function renderEvaluation(data) {
  const panel = $("evaluation-content");
  const status = $("evaluation-status");
  panel.replaceChildren();
  if (!data.available) {
    status.dataset.tone = "neutral";
    status.textContent = "暂无记录";
    panel.append(node("p", "muted", data.message || "工作台尚未读取到可核对的实验记录。"));
    return;
  }
  status.dataset.tone = "good";
  status.textContent = "实验已记录";
  const heading = node("div", "evaluation-title");
  const archive = typeof data.dataset?.path === "string" ? data.dataset.path.split(/[\\/]/).pop() : "";
  const dataName = present(data.dataset) || data.dataset?.name || archive || "固定样本评估";
  heading.append(node("h3", "", dataName));
  if (Number.isFinite(data.sample_count)) {
    const short = shortHash(data.dataset?.sha256);
    const provenance = node("p", "muted", `${number.format(data.sample_count)} 个样本${short ? ` · SHA-256 ${short}` : ""}`);
    if (short) provenance.title = data.dataset.sha256;
    heading.append(provenance);
  }
  if (typeof data.protocol === "string") heading.append(node("p", "muted", data.protocol));
  panel.append(heading);

  const comparison = node("div", "evaluation-layout");
  const tableContainer = node("div", "evaluation-table");
  const table = node("table");
  const head = node("thead");
  const labels = ["方法", "PSNR ↑ dB", "SAM ↓ °", "ERGAS ↓", "RMSE ↓"];
  const headingRow = node("tr");
  for (const label of labels) {
    const field = node("th", "", label);
    field.scope = "col";
    headingRow.append(field);
  }
  head.append(headingRow);
  const rows = node("tbody");
  const names = { lms: "LMS 上采样", ...guidanceNames };
  for (const [key, scores] of Object.entries(data.models || {})) {
    if (!scores || typeof scores !== "object") continue;
    const row = node("tr");
    const deployed = scores.checkpoint_sha256 && scores.checkpoint_sha256 === state.health?.model_sha256;
    if (deployed) row.dataset.current = "true";
    const method = node("th", "evaluation-method", names[key] || key);
    method.scope = "row";
    if (deployed) method.append(node("small", "", "当前加载"));
    row.append(method);
    for (const value of [
      metric(scores.psnr), metric(scores.sam_deg, 3), metric(scores.ergas, 3), metric(scores.rmse, 5),
    ]) row.append(node("td", "", value || "—"));
    rows.append(row);
  }
  if (rows.children.length) {
    table.append(head, rows);
    tableContainer.append(table);
    comparison.append(tableContainer);
  }
  const preview = artifactUrl(data.files?.["preview.png"]);
  if (preview) {
    const visual = node("div", "evaluation-visual");
    visual.append(comparisonFigure(preview, "评估样本的融合结果对照图", "评测产物 · 同一区域对照", ""));
    comparison.append(visual);
  }
  if (comparison.children.length) panel.append(comparison);
  else panel.append(node("p", "muted", "实验记录中没有可显示的指标或预览。"));
  const files = fileLinks(data.files, "downloads");
  if (files.children.length) panel.append(files);
  if (data.protocol && typeof data.protocol === "object") panel.append(rawReport(data.protocol, "查看评估协议"));
}

async function loadEvaluation() {
  try {
    state.evaluation = await request("/api/evaluation");
    renderEvaluation(state.evaluation);
  } catch (error) {
    const message = node("p", "feedback", error.message);
    message.dataset.tone = "error";
    $("evaluation-content").replaceChildren(message);
    $("evaluation-status").dataset.tone = "error";
    $("evaluation-status").textContent = "读取失败";
  }
}

async function loadHealth() {
  const label = $("service-label");
  const status = $("service-state");
  try {
    const data = await request("/api/health");
    state.health = data;
    status.dataset.tone = data.model_ready ? "good" : "warn";
    label.textContent = data.model_ready ? "模型已就绪" : "模型未就绪";
    if (data.model_ready) {
      const kind = data.model_guidance === "raw_pan" ? "PAN" : data.model_guidance === "sobel" ? "Sobel" : "";
      const details = [kind, data.model_device && String(data.model_device).toUpperCase()].filter(Boolean);
      if (details.length) label.textContent += " · " + details.join(" ");
    }
    status.title = data.model_issue || [guidanceNames[data.model_guidance], data.model_sha256].filter(Boolean).join(" · ");
    const rules = data.agent_ready && data.agent_mode === "rules";
    $("agent-status").textContent = rules ? "规则草稿"
      : data.agent_ready ? (data.agent_mode === "ollama" ? "Ollama 草稿" : "可生成草稿") : "未配置 · 可手动提交";
    $("agent-examples").hidden = !rules;
    $("agent-message").placeholder = rules ? ruleAll : "例如，选出通过预检的影像，跳过需要复核的影像。";
    $("generate-plan").textContent = rules ? "生成规则草稿" : "生成任务草稿";
    $("generate-plan").disabled = !data.agent_ready;
    $("open-upload").disabled = data.geo_ready === false;
  } catch {
    status.dataset.tone = "error";
    label.textContent = "服务不可达";
    $("agent-status").textContent = "暂不可用";
    $("agent-examples").hidden = true;
    $("generate-plan").disabled = true;
  }
  renderSelection();
  if (state.jobDetail?.status === "failed") renderJobDetail(state.jobDetail);
  if (state.evaluation) renderEvaluation(state.evaluation);
}

async function pollJobs() {
  if (document.visibilityState !== "hidden") await loadJobs({ quiet: true });
  const active = state.jobs.some((job) => activeStatuses.has(job.status));
  setTimeout(pollJobs, active ? 1800 : 9000);
}

void loadHealth();
void loadScenes();
void loadEvaluation();
void pollJobs();
