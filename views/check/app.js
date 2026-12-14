const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
const form = document.getElementById("generation-form");
const editor = document.getElementById("editor");
const outputOptions = document.getElementById("output-options");
const outputMp4 = document.getElementById("output-mp4");
const outputTja = document.getElementById("output-tja");
const generateButton = document.getElementById("generate");
const checkButton = document.getElementById("check");
const downloadTemplateButton = document.getElementById("download");
const downloadGeneratedButton = document.getElementById("download-generated");
const downloadVideo = document.getElementById("download-video");
const videoResult = document.getElementById("video-result");
const videoPreview = document.getElementById("video-preview");
const previewTitle = document.getElementById("preview-title");
const preview = document.getElementById("preview");
const previewEmpty = document.getElementById("preview-empty");
const generationDetails = document.getElementById("generation-details");
const status = document.getElementById("status");

const pageHints = {
  input_mode: "",
  audio_files: "Audio8 根据音乐配谱，最多分析前 180 秒。请填准 BPM 和偏移。",
  don_sound: "留空使用内置默认咚音效；可在插件设置中保存为全局默认。",
  ka_sound: "留空使用内置默认咔音效；可在插件设置中保存为全局默认。",
  requirements: "制谱备注。模型使用页面上的结构化参数。",
  "chart.course": "模型生成支持鬼谱和里谱。",
  "chart.bpm": "模型生成支持 120～240 BPM。",
  "chart.beats": "每小节 4 拍。模型生成 1～32 拍，空白模板最长 1024 拍。",
};

const fileFieldConfig = {
  audio_files: {
    placeholder: "请选择参考音频",
    buttonText: "上传音频",
    endpoint: "audio",
    uploadingText: "正在上传参考音频…",
  },
  don_sound: {
    placeholder: "使用内置默认咚音效",
    buttonText: "上传咚音效",
    endpoint: "sounds/don",
    uploadingText: "正在上传自定义咚音效…",
  },
  ka_sound: {
    placeholder: "使用内置默认咔音效",
    buttonText: "上传咔音效",
    endpoint: "sounds/ka",
    uploadingText: "正在上传自定义咔音效…",
  },
};

let schema = {};
let ready = false;
let generated = null;
let videoUrl = null;

const byId = (id) => document.getElementById(id);
const modelPage = byId("model-page");
const modelTab = byId("open-models");
const generatorTab = byId("open-generator");
const confirmPanel = byId("confirm-switch");
const styleNames = { stamina: "偏体力", balanced: "均衡", complex: "偏复合" };
let catalog = null;
let selected = null;
let updatingModels = false;

function activeVersion() {
  return catalog?.versions.find((item) => item.id === catalog.active);
}

function updateAudioVisibility() {
  const mode = form.elements.namedItem("input_mode");
  if (!mode) return;
  const audio = mode.value === "audio";
  const version = activeVersion();
  const showControls = audio && version?.style_controls;
  form.querySelector('[data-setting="audio_files"]').hidden = !audio;
  for (const field of form.querySelectorAll('[data-setting="model.pressure"], [data-setting="model.style"], .advanced-panel')) {
    field.hidden = audio;
  }
  for (const field of form.querySelectorAll('[data-setting="model.audio_style"], [data-setting="sampling.audio_temperature"]')) {
    field.hidden = !showControls;
  }
  const hint = byId("audio-version");
  hint.hidden = !audio;
  hint.textContent = version
    ? "Audio8 " + version.name + "。" + (catalog.warning || (showControls
      ? "固定种子可对比同一落点下的不同配色。"
      : "原版使用固定配色规则。要调风格和温度，请到「模型版本」切换。"))
    : "未获取到 Audio8 版本，请到「模型版本」刷新。";
}

function node(tag, value, cls) {
  const element = document.createElement(tag);
  element.textContent = value;
  if (cls) element.className = cls;
  return element;
}

function renderScores() {
  const data = byId("score-split").value === "test" ? catalog?.test_benchmark : catalog?.benchmark;
  const table = byId("score-table");
  const sample = byId("score-sample");
  const note = byId("score-note");
  table.replaceChildren();
  note.textContent = "";
  if (!data?.versions) {
    sample.textContent = "暂无可核对的评分。仍可手动切换版本。";
    return;
  }
  const scores = catalog.versions.map((v) => data.versions[v.id]);
  const reference = scores.find(Boolean);
  const percent = (value) => (value * 100).toFixed(2) + "%";
  sample.textContent = (data.split === "val" ? "验证集" : "测试集") + " · " + data.groups + " 组 · " +
    data.windows + " 个八小节片段 · 固定 " + data.grid + " 分网格 · " +
    styleNames[data.style] + " · 温度 " + data.temperature + " · 起始种子 " + data.seed;
  const header = table.createTHead().insertRow();
  header.append(node("th", "指标"));
  for (const item of catalog.versions) {
    const th = node("th", item.name, item.id === catalog.active ? "current" : "");
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  const metrics = [
    ["onset", "落点 F1 ↑"], ["color", "红蓝命中 ↑"], ["size", "大小命中 ↑"],
    ["note_macro", "四类音符宏 F1 ↑"], ["triple", "三连全对 ↑"],
    ["tv4", "四音分布距离 ↓", (v) => v.toFixed(4)],
    ["switch_rate", "快速段换色率"], ["common", "重合打数", String], ["triples", "可比三连组数", String],
    ["five_correct", "五连全对 / 可比", (n, s) => n + " / " + s.fives],
    ["seven_correct", "七连全对 / 可比", (n, s) => n + " / " + s.sevens],
    ["stamina", "偏体力换色率"], ["balanced", "均衡换色率"], ["complex", "偏复合换色率"],
    ["ordered", "三档递增 / 可调", (n, s) => n + " / " + s.style_windows],
  ];
  for (const [key, label, format = percent] of metrics) {
    const row = body.insertRow();
    const th = node("th", label);
    th.scope = "row";
    row.append(th);
    scores.forEach((score, index) => {
      const value = score?.[key];
      row.append(node("td", Number.isFinite(value) ? format(value, score) : "—",
        catalog.versions[index].id === catalog.active ? "current" : ""));
    });
  }
  note.textContent = (Number.isFinite(reference?.target_switch) ? "人工谱快速段换色率 " + percent(reference.target_switch) + "。" : "") +
    "四音分布距离越小越接近人工谱。红蓝和大小只看重合落点，连段要求每个落点都重合。" +
    "末四行只统计至少有 8 对可调相邻音的片段，按片段平均。原版忽略风格和温度。" +
    "已知 BPM 和偏移，未评估自动判拍或玩家体验。横线表示不适用或缺少评分。";
}

function modelStatus(message, error = false) {
  const status = byId("model-status");
  status.textContent = message;
  status.hidden = !message;
  status.toggleAttribute("data-error", error);
}

function cancelSwitch() {
  selected = null;
  confirmPanel.hidden = true;
}

function showModels(data) {
  catalog = data;
  const active = activeVersion();
  byId("active-release").textContent = "Audio8 " + active.name + (data.pinned ? " · 已固定" : "");
  cancelSwitch();
  const list = byId("release-list");
  list.replaceChildren();
  for (const item of data.versions) {
    const current = item.id === active.id;
    const card = node("article", "", current ? "release current" : "release");
    const title = node("h3", item.name);
    if (current) title.append(node("span", "使用中"));
    card.append(title, node("p", item.description), node("small", item.date +
      (data.default === item.id ? " · 默认版本" : "") + " · " + item.id));
    const details = node("details", "");
    details.append(node("summary", "训练批次与 SHA-256"), node("code", item.run));
    const names = { placement: "落点", color: "音符", palette: "统计", gru: "GRU" };
    for (const [key, hash] of Object.entries(item.hashes)) {
      if (hash) details.append(node("code", names[key] + " " + hash));
    }
    const button = node("button", current ? (data.pinned ? "已固定" : "固定此版本") : "切换至此版本");
    button.type = "button";
    button.setAttribute("aria-label", button.textContent + " " + item.name);
    button.disabled = current && data.pinned;
    button.addEventListener("click", () => {
      selected = item;
      byId("switch-text").textContent = "将 Audio8 固定为 " + item.name +
        "。系统会先校验模型并试运行，成功后保存选择，重启后继续使用。";
      confirmPanel.hidden = false;
      byId("apply-switch").focus();
    });
    card.append(details, button);
    list.append(card);
  }
  modelStatus(data.warning, Boolean(data.warning));
  if (!data.test_benchmark) byId("score-split").value = "val";
  updateAudioVisibility();
  renderScores();
}

async function syncModels(switchTo = null) {
  if (updatingModels) return;
  updatingModels = true;
  generatorTab.disabled = true;
  byId("refresh-models").disabled = true;
  byId("release-list").inert = true;
  confirmPanel.inert = true;
  modelStatus(switchTo ? "正在校验权重并试运行…" : "正在读取版本…");
  try {
    const data = switchTo
      ? await bridge.apiPost("models/switch", { version: switchTo.id, expected: catalog.active })
      : await bridge.apiGet("models");
    showModels(data);
    if (switchTo) modelStatus("已固定 " + activeVersion().name + "，后续音频生成将使用此版本。");
  } catch (error) {
    cancelSwitch();
    if (switchTo) {
      try { showModels(await bridge.apiGet("models")); }
      catch { byId("active-release").textContent = "Audio8 版本待刷新"; }
    } else if (!catalog) {
      byId("active-release").textContent = "Audio8 版本待刷新";
    }
    modelStatus((error.message || "无法读取模型状态。") + " 可刷新确认当前版本。", true);
  } finally {
    updatingModels = false;
    generatorTab.disabled = false;
    byId("refresh-models").disabled = false;
    byId("release-list").inert = false;
    confirmPanel.inert = false;
  }
}

function openModels(open) {
  if (updatingModels) return;
  form.hidden = open;
  modelPage.hidden = !open;
  generatorTab.setAttribute("aria-pressed", String(!open));
  modelTab.setAttribute("aria-pressed", String(open));
  cancelSwitch();
  if (open) syncModels();
}

byId("apply-switch").addEventListener("click", () => syncModels(selected));
byId("cancel-switch").addEventListener("click", cancelSwitch);
byId("refresh-models").addEventListener("click", () => syncModels());
byId("score-split").addEventListener("change", renderScores);
generatorTab.addEventListener("click", () => openModels(false));
modelTab.addEventListener("click", () => openModels(true));

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function setBusy(busy) {
  modelTab.disabled = busy;
  editor.disabled = busy || !ready;
  outputOptions.disabled = editor.disabled;
  generateButton.disabled = editor.disabled;
  downloadTemplateButton.disabled = editor.disabled;
  checkButton.disabled = busy;
  downloadGeneratedButton.disabled = busy;
}

async function runAction(message, action) {
  setBusy(true);
  setStatus(message);
  try {
    await action();
  } catch (error) {
    setStatus(error.message || "操作失败，请重试。", true);
  } finally {
    setBusy(false);
  }
}

function fileControl(path, meta, selection, files) {
  const cfg = fileFieldConfig[path] ?? fileFieldConfig.audio_files;
  const select = document.createElement("select");
  select.add(new Option(cfg.placeholder, ""));
  for (const file of files) select.add(new Option(file.name, file.reference));
  if (Array.isArray(selection) && selection.length === 1) {
    const stored = selection[0];
    if (files.some((file) => file.reference === stored)) select.value = stored;
  }

  const uploader = document.createElement("input");
  uploader.type = "file";
  uploader.accept = meta.file_types.map((extension) => "." + extension).join(",");
  uploader.hidden = true;
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = cfg.buttonText;
  button.addEventListener("click", () => uploader.click());
  uploader.addEventListener("change", async () => {
    const file = uploader.files[0];
    if (!file) return;
    await runAction(cfg.uploadingText, async () => {
      const uploaded = await bridge.upload(cfg.endpoint, file);
      select.add(new Option(uploaded.name, uploaded.reference));
      select.value = uploaded.reference;
      setStatus("已选中 " + uploaded.name + "。");
    });
    uploader.value = "";
  });
  const controls = document.createElement("div");
  controls.className = "file-controls";
  controls.append(select, button, uploader);
  return { input: select, controls };
}

function renderField(container, path, meta, value, files) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  wrapper.dataset.setting = path;
  const label = document.createElement("label");
  label.textContent = meta.description;

  let input;
  let controls;
  if (meta.type === "file") {
    ({ input, controls } = fileControl(path, meta, value, files));
  } else if (meta.options) {
    input = document.createElement("select");
    meta.options.forEach((option, index) => {
      input.add(new Option(meta.labels?.[index] ?? option, option));
    });
    input.value = value ?? "";
  } else if (meta.type === "text") {
    input = document.createElement("textarea");
    input.rows = 3;
    input.value = value ?? "";
  } else {
    input = document.createElement("input");
    input.type = { int: "number", float: "number", bool: "checkbox" }[meta.type] ?? "text";
    if (input.type === "number") {
      input.step = meta.type === "int" ? "1" : "any";
      if (meta.slider) {
        input.min = meta.slider.min;
        input.max = meta.slider.max;
      }
    }
    if (input.type === "checkbox") input.checked = value === true;
    else input.value = value ?? "";
  }

  input.id = "setting-" + path.replaceAll(".", "-");
  input.name = path;
  label.htmlFor = input.id;
  wrapper.append(label, controls ?? input);
  const hint = pageHints[path] ?? meta.hint;
  if (hint) {
    const note = document.createElement("small");
    note.id = input.id + "-hint";
    note.textContent = hint;
    input.setAttribute("aria-describedby", note.id);
    wrapper.append(note);
  }
  container.append(wrapper);
}

function renderGroup(key, meta, values) {
  const advanced = key === "sampling";
  const panel = document.createElement(advanced ? "details" : "section");
  panel.className = "panel " + (advanced ? "advanced-panel" : "settings-panel");
  const heading = document.createElement(advanced ? "summary" : "h2");
  heading.textContent = meta.description;
  const fields = document.createElement("div");
  fields.className = key === "chart" ? "fields chart-fields" : "fields";
  const items = key === "chart" && meta.items.title
    ? { title: meta.items.title, ...meta.items }
    : meta.items;
  for (const [name, field] of Object.entries(items)) {
    renderField(fields, key + "." + name, field, values?.[name], []);
  }
  panel.append(heading, fields);
  return panel;
}

function renderSettings(data) {
  const chart = document.getElementById("chart-fields");
  const source = document.getElementById("source-fields");
  const models = document.getElementById("model-fields");
  for (const [key, meta] of Object.entries(data.schema)) {
    if (key === "render_video") continue;
    if (meta.type === "object") {
      (key === "chart" ? chart : models).append(renderGroup(key, meta, data.settings[key]));
    } else {
      const fieldFiles = data.files?.[key] ?? (key === "audio_files" ? data.audio : []);
      renderField(source, key, meta, data.settings[key], fieldFiles);
    }
  }

  const inputMode = form.elements.namedItem("input_mode");
  const style = models.querySelector('[data-setting="model.audio_style"]');
  const temperature = models.querySelector('[data-setting="sampling.audio_temperature"]');
  if (style && temperature) style.after(temperature);
  inputMode.addEventListener("change", updateAudioVisibility);
  updateAudioVisibility();
  document.getElementById("source-panel").hidden = false;

  (data.settings.render_video === true ? outputMp4 : outputTja).checked = true;
  updateGenerateLabel();
  schema = data.schema;
}

function readFields(fields, prefix = "") {
  const values = {};
  for (const [key, meta] of Object.entries(fields)) {
    const path = prefix + key;
    if (meta.type === "object") {
      values[key] = readFields(meta.items, path + ".");
    } else if (path === "render_video") {
      values[key] = outputMp4.checked;
    } else {
      const input = form.elements.namedItem(path);
      if ((path === "model.audio_style" || path === "sampling.audio_temperature")
          && input.closest(".field").hidden) continue;
      if (meta.type === "file") values[key] = input.value ? [input.value] : [];
      else if (input.type === "number") values[key] = input.valueAsNumber;
      else if (input.type === "checkbox") values[key] = input.checked;
      else values[key] = input.value;
    }
  }
  return values;
}

function updateGenerateLabel() {
  generateButton.textContent = outputMp4.checked ? "生成 TJA 和 MP4" : "生成 TJA";
}

function showVideo(base64) {
  if (videoUrl) {
    videoPreview.removeAttribute("src");
    videoPreview.load();
    downloadVideo.removeAttribute("href");
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }
  videoResult.hidden = !base64;
  downloadVideo.hidden = !base64;
  if (!base64) return;

  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  videoUrl = URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
  videoPreview.src = videoUrl;
  downloadVideo.href = videoUrl;
}

function showPreview(title, tja) {
  previewTitle.textContent = title;
  preview.textContent = tja;
  preview.hidden = false;
  previewEmpty.hidden = true;
}

function previewTemplate(report) {
  if (!report.valid) {
    setStatus(report.message, true);
    return;
  }
  generated = null;
  downloadGeneratedButton.hidden = true;
  generationDetails.hidden = true;
  showVideo();
  showPreview("空白 TJA 模板", report.tja);
  setStatus(report.generation_error || "参数检查通过，可以生成谱面。", Boolean(report.generation_error));
}

async function loadSettings() {
  await runAction("正在读取插件设置…", async () => {
    if (!bridge) throw new Error("请从 AstrBot 管理面板侧栏打开「TJA生成器」。");
    const [data, report] = await Promise.all([bridge.apiGet("settings"), bridge.apiGet("check")]);
    renderSettings(data);
    ready = true;
    previewTemplate(report);
  });
}

function downloadTja(tja, filename) {
  const file = new Blob([tja], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

outputOptions.addEventListener("change", updateGenerateLabel);
checkButton.addEventListener("click", () => {
  if (!ready) return loadSettings();
  return runAction("正在检查本次参数…", async () => {
    previewTemplate(await bridge.apiPost("check", { settings: readFields(schema) }));
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generateButton.disabled) return;
  const settings = readFields(schema);
  await runAction(settings.render_video ? "正在生成谱面和 MP4…" : "正在生成谱面…", async () => {
    const payload = { settings };
    if (settings.input_mode === "audio" && catalog) payload.expected_version = catalog.active;
    generated = await bridge.apiPost("generate", payload);
    showPreview("生成的 TJA", generated.tja);
    const modelName = generated.model.endsWith("-audio8") ? "Audio8 " + (generated.model_name || "") : "First8";
    const colors = generated.color_style ? " · " + styleNames[generated.color_style] + " · 温度 " + generated.temperature : "";
    generationDetails.textContent = modelName + colors + " · " + generated.beats + " 拍 · " + generated.hits + " 打 · 种子 " + generated.seed;
    generationDetails.title = "模型 " + generated.model;
    generationDetails.hidden = false;
    downloadGeneratedButton.hidden = false;
    showVideo(generated.video_mp4);
    const message = generated.video_error
      ? "TJA 已生成。" + generated.video_error
      : "生成完成，可以下载 " + (generated.video_mp4 ? "TJA 和 MP4。" : "TJA。");
    const audioHint = generated.audio_name ? "试打时请把参考音频放在 TJA 同目录。" : "";
    setStatus(message + audioHint, Boolean(generated.video_error));
  });
});

downloadGeneratedButton.addEventListener("click", () => {
  downloadTja(generated.tja, "chart-generated.tja");
});
downloadTemplateButton.addEventListener("click", () => runAction("正在准备空白 TJA…", async () => {
  const report = await bridge.apiPost("check", { settings: readFields(schema) });
  if (!report.valid) throw new Error(report.message);
  downloadTja(report.tja, "chart-template.tja");
  setStatus("已下载空白 TJA 模板。");
}));

function applyTheme(context) {
  document.documentElement.style.colorScheme = context.isDark ? "dark" : "light";
}

try {
  if (!bridge) throw new Error("请从 AstrBot 管理面板侧栏打开「TJA生成器」。");
  applyTheme(await bridge.ready());
  bridge.onContext(applyTheme);
  await Promise.all([loadSettings(), syncModels()]);
} catch (error) {
  setStatus(error.message || "连接 AstrBot 管理面板失败，请刷新页面。", true);
}
