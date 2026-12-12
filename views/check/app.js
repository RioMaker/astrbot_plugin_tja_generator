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

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function setBusy(busy) {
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
  const audioField = source.querySelector('[data-setting="audio_files"]');
  const parameterFields = models.querySelectorAll(
    '[data-setting="model.pressure"], [data-setting="model.style"], .advanced-panel'
  );
  const updateAudioVisibility = () => {
    const audio = inputMode.value === "audio";
    audioField.hidden = !audio;
    for (const field of parameterFields) field.hidden = audio;
  };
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
    generated = await bridge.apiPost("generate", { settings });
    showPreview("生成的 TJA", generated.tja);
    const modelName = generated.model.endsWith("-audio8") ? "Audio8" : "First8";
    generationDetails.textContent = modelName + " · " + generated.beats + " 拍 · " + generated.hits + " 打 · 种子 " + generated.seed;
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
  await loadSettings();
} catch (error) {
  setStatus(error.message || "连接 AstrBot 管理面板失败，请刷新页面。", true);
}
