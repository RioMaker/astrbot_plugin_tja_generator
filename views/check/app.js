const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
const form = document.getElementById("generation-form");
const parameterFields = document.getElementById("generation-parameters");
const parameterInputs = [...parameterFields.querySelectorAll("input")];
const templateInputs = parameterInputs.filter((input) => input.name !== "difficulty_constant");
const checkButton = document.getElementById("check");
const generateButton = document.getElementById("generate");
const outputOptions = document.getElementById("output-options");
const outputTja = document.getElementById("output-tja");
const outputMp4 = document.getElementById("output-mp4");
const downloadTemplateButton = document.getElementById("download");
const downloadGeneratedButton = document.getElementById("download-generated");
const result = document.getElementById("result");
const requestContext = document.getElementById("request-context");
const status = document.getElementById("status");
const preview = document.getElementById("preview");
const previewTitle = document.getElementById("preview-title");
const generationDetails = document.getElementById("generation-details");
const videoResult = document.getElementById("video-result");
const videoPreview = document.getElementById("video-preview");
const downloadVideo = document.getElementById("download-video");
let ready = false;
let generated = null;
let videoUrl = null;

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function setBusy(busy) {
  checkButton.disabled = busy;
  parameterFields.disabled = busy || !ready;
  generateButton.disabled = busy || !ready;
  outputOptions.disabled = busy || !ready;
  downloadTemplateButton.disabled = busy || !ready;
  downloadGeneratedButton.disabled = busy || !generated;
}

function readParameters(inputs = parameterInputs) {
  const parameters = {};
  for (const input of inputs) {
    if (!input.reportValidity()) return null;
    parameters[input.name] = input.valueAsNumber;
  }
  return parameters;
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
  videoResult.hidden = true;
  if (!base64) return;

  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  videoUrl = URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
  videoPreview.src = videoUrl;
  downloadVideo.href = videoUrl;
  videoResult.hidden = false;
}

async function checkSettings() {
  const loadingDefaults = !ready;
  const parameters = loadingDefaults ? {} : readParameters();
  if (!parameters) return;
  setBusy(true);
  generated = null;
  showVideo();
  result.hidden = true;
  requestContext.hidden = true;
  setStatus(loadingDefaults ? "正在读取已保存的配置…" : "正在检查本次参数…");
  try {
    const report = await bridge.apiGet("check", parameters);
    if (loadingDefaults) {
      for (const input of parameterInputs) {
        input.value = report.defaults?.[input.name] ?? "";
      }
      (report.render_video ? outputMp4 : outputTja).checked = true;
      updateGenerateLabel();
      ready = true;
    }
    if (!report.valid) {
      setStatus(report.message, true);
      return;
    }
    document.getElementById("mode").textContent = report.mode === "audio" ? "音频 + 参数" : "仅参数";
    document.getElementById("audio").textContent = report.audio_name || "未使用";
    document.getElementById("requirements").textContent = report.requirements || "未填写";
    preview.textContent = report.tja;
    previewTitle.textContent = "空白 TJA 模板";
    generationDetails.hidden = true;
    requestContext.hidden = false;
    result.hidden = false;
    setStatus(report.generation_error || "参数检查通过，可以生成谱面。", Boolean(report.generation_error));
  } catch (error) {
    setStatus(error.message || "读取失败，请重新检查。", true);
  } finally {
    setBusy(false);
  }
}

outputOptions.addEventListener("change", updateGenerateLabel);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generateButton.disabled) return;
  const parameters = readParameters();
  if (!parameters) return;
  const renderVideo = outputMp4.checked;
  setBusy(true);
  setStatus(renderVideo ? "正在生成谱面和 MP4…" : "正在用 Transformer 生成谱面…");
  try {
    const { video_mp4: videoMp4, video_error: videoError, ...chart } = await bridge.apiPost("generate", {
      ...parameters,
      render_video: renderVideo,
    });
    generated = chart;
    preview.textContent = generated.tja;
    previewTitle.textContent = "生成的 TJA";
    generationDetails.textContent = `${generated.beats} 拍 · ${generated.hits} 打 · 种子 ${generated.seed} · 模型 ${generated.model}`;
    generationDetails.hidden = false;
    result.hidden = false;
    showVideo(videoMp4);
    const audioHint = generated.audio_name ? "试打时请把参考音频放在 TJA 同目录。" : "";
    const files = videoMp4 ? "TJA 和 MP4" : "TJA";
    setStatus(videoError ? `TJA 已生成。${videoError}` : `生成完成，可以下载 ${files}。${audioHint}`, Boolean(videoError));
  } catch (error) {
    setStatus(error.message || "生成失败，请检查本次参数。", true);
  } finally {
    setBusy(false);
  }
});

downloadGeneratedButton.addEventListener("click", () => {
  const file = new Blob([generated.tja], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = "chart-generated.tja";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

downloadTemplateButton.addEventListener("click", async () => {
  const parameters = readParameters(templateInputs);
  if (!parameters) return;
  setBusy(true);
  try {
    await bridge.download("template", parameters, "chart-template.tja");
    setStatus("已请求下载 chart-template.tja。");
  } catch (error) {
    setStatus(error.message || "下载失败，请检查本次参数。", true);
  } finally {
    setBusy(false);
  }
});
checkButton.addEventListener("click", checkSettings);

function applyTheme(context) {
  document.documentElement.style.colorScheme = context.isDark ? "dark" : "light";
}

try {
  if (!bridge) throw new Error("请从 AstrBot 管理面板的侧栏打开「TJA生成器」。");
  applyTheme(await bridge.ready());
  bridge.onContext(applyTheme);
  await checkSettings();
} catch (error) {
  setStatus(error.message || "连接 AstrBot 管理面板失败，请刷新页面。", true);
}
