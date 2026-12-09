const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
const checkButton = document.getElementById("check");
const downloadButton = document.getElementById("download");
const result = document.getElementById("result");
const status = document.getElementById("status");

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

async function checkSettings() {
  checkButton.disabled = true;
  downloadButton.disabled = true;
  result.hidden = true;
  setStatus("正在检查已保存的配置…");
  try {
    const report = await bridge.apiGet("check");
    if (!report.valid) {
      setStatus(report.message, true);
      return;
    }
    document.getElementById("mode").textContent = report.mode === "audio" ? "音频 + 参数" : "仅参数";
    document.getElementById("audio").textContent = report.audio_name || "未使用";
    document.getElementById("video").textContent = report.render_video ? "已勾选，渲染待接入" : "关闭";
    document.getElementById("requirements").textContent = report.requirements || "未填写";
    document.getElementById("preview").textContent = report.tja;
    result.hidden = false;
    downloadButton.disabled = false;
    setStatus("配置检查通过，可以下载模板。");
  } catch (error) {
    setStatus(error.message || "读取失败，请重新检查。", true);
  } finally {
    checkButton.disabled = false;
  }
}

downloadButton.addEventListener("click", async () => {
  checkButton.disabled = true;
  downloadButton.disabled = true;
  try {
    await bridge.download("template", {}, "chart-template.tja");
    setStatus("已请求下载 chart-template.tja。");
  } catch (error) {
    setStatus(error.message || "下载失败，请重新检查配置。", true);
  } finally {
    checkButton.disabled = false;
    downloadButton.disabled = false;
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
