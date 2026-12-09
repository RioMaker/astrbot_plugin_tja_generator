const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
const checkButton = document.getElementById("check");
const generateButton = document.getElementById("generate");
const downloadTemplateButton = document.getElementById("download");
const downloadGeneratedButton = document.getElementById("download-generated");
const result = document.getElementById("result");
const status = document.getElementById("status");
const preview = document.getElementById("preview");
const previewTitle = document.getElementById("preview-title");
const generationDetails = document.getElementById("generation-details");
let report = null;
let generated = null;

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function setBusy(busy) {
  checkButton.disabled = busy;
  generateButton.disabled = busy || !report?.valid || Boolean(report.generation_error);
  downloadTemplateButton.disabled = busy || !report?.valid;
  downloadGeneratedButton.disabled = busy || !generated;
}

async function checkSettings() {
  setBusy(true);
  report = null;
  generated = null;
  result.hidden = true;
  setStatus("正在检查已保存的配置…");
  try {
    report = await bridge.apiGet("check");
    if (!report.valid) {
      setStatus(report.message, true);
      return;
    }
    document.getElementById("mode").textContent = report.mode === "audio" ? "音频 + 参数" : "仅参数";
    document.getElementById("audio").textContent = report.audio_name || "未使用";
    document.getElementById("video").textContent = report.render_video ? "已勾选，渲染待接入" : "关闭";
    document.getElementById("requirements").textContent = report.requirements || "未填写";
    preview.textContent = report.tja;
    previewTitle.textContent = "空白 TJA 模板";
    generationDetails.hidden = true;
    result.hidden = false;
    setStatus(report.generation_error || "配置检查通过，可以生成谱面。");
  } catch (error) {
    setStatus(error.message || "读取失败，请重新检查。", true);
  } finally {
    setBusy(false);
  }
}

generateButton.addEventListener("click", async () => {
  setBusy(true);
  setStatus("正在用 Transformer 生成谱面…");
  try {
    generated = await bridge.apiPost("generate", {});
    preview.textContent = generated.tja;
    previewTitle.textContent = "生成的 TJA";
    generationDetails.textContent = `${generated.hits} 打 · 种子 ${generated.seed} · 模型 ${generated.model}`;
    generationDetails.hidden = false;
    const audioHint = generated.audio_name ? "试打时请把参考音频放在 TJA 同目录。" : "";
    setStatus("生成完成，可以下载 TJA。" + audioHint);
  } catch (error) {
    setStatus(error.message || "生成失败，请重新检查配置。", true);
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
  setBusy(true);
  try {
    await bridge.download("template", {}, "chart-template.tja");
    setStatus("已请求下载 chart-template.tja。");
  } catch (error) {
    setStatus(error.message || "下载失败，请重新检查配置。", true);
  } finally {
    setBusy(false);
  }
});
checkButton.addEventListener("click", checkSettings);

function applyTheme(context) {
  document.documentElement.style.colorScheme = context.isDark ? "dark" : "light";
}

try {
  if (!bridge) throw new Error("请从 AstrBot 管理面板的插件详情中打开此页。");
  applyTheme(await bridge.ready());
  bridge.onContext(applyTheme);
  await checkSettings();
} catch (error) {
  setStatus(error.message || "连接 AstrBot 管理面板失败，请刷新页面。", true);
}
