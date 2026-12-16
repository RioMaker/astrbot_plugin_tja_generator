const byId = id => document.getElementById(id);
const mib = 1024 * 1024;
const sources = { page: "管理页", practice: "练习谱", record: "聊天语音", file: "聊天文件", song: "按歌名" };

function size(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < mib) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1024 * mib) return (bytes / mib).toFixed(1) + " MiB";
  return (bytes / mib / 1024).toFixed(2) + " GiB";
}

export function initHistory({ bridge, downloadTja, videoBlobUrl, node }) {
  const page = byId("history-page");
  const list = byId("history-list");
  const status = byId("history-status");
  const limit = byId("history-limit");
  const dialog = byId("limit-dialog");
  const video = byId("record-video");
  const link = byId("record-download");
  let current, selected, videoUrl;

  function note(message, error = false) {
    status.textContent = message;
    status.toggleAttribute("data-error", error);
  }

  async function run(message, action) {
    if (page.inert) return;
    page.inert = true;
    note(message);
    try {
      await action();
    } catch (error) {
      note(error.message || "读取存档失败，请刷新后重试。", true);
    } finally {
      page.inert = false;
    }
  }

  function clearVideo() {
    video.hidden = link.hidden = true;
    if (!videoUrl) return;
    video.removeAttribute("src");
    video.load();
    link.removeAttribute("href");
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }

  function storage(data) {
    limit.value = data.limit_mb;
    byId("save-limit").disabled = true;
    const capacity = data.limit_mb * mib;
    byId("storage-size").textContent = size(data.total_bytes) + " / " + size(capacity);
    byId("storage-bar").value = Math.min(1, data.total_bytes / capacity);
    byId("storage-breakdown").textContent = "谱面和记录 " + size(data.chart_bytes)
      + "　·　配乐 " + size(data.audio_bytes) + "（" + data.audio_count + " 份）"
      + (data.chart_bytes > capacity ? "　谱面数据已超过上限，请提高上限以保留配乐。" : "");
  }

  async function select(item, scroll = false) {
    clearVideo();
    selected = item;
    byId("record-content").hidden = true;
    for (const row of list.children) row.setAttribute("aria-pressed", String(row.dataset.id === String(item.id)));
    byId("record-title").textContent = "#" + item.id + "　" + item.title;
    byId("record-info").textContent = item.model + " · 种子 " + item.seed
      + (item.audio_name ? " · " + item.audio_name : "");
    const data = await bridge.apiGet("history", { id: item.id });
    byId("record-preview").textContent = data.tja;
    byId("record-preview").scrollTop = 0;
    byId("record-audio").hidden = !item.has_audio;
    byId("record-render").textContent = item.has_audio ? "重渲染 MP4" : "渲染纯鼓点视频";
    byId("record-content").hidden = false;
    const fallback = item.source === "page" ? "请检查上传库。"
      : "可在原会话用 /tjar #" + item.id + " 尝试取回，或手动引用音频重播。";
    note(!item.has_audio && item.audio_name ? "本地没有配乐。" + fallback : "重渲染沿用这份谱面的音符、变速和滚动速度。");
    if (scroll && matchMedia("(max-width: 51rem)").matches) byId("history-detail").scrollIntoView();
  }

  async function load(number, preserve = false) {
    current = await bridge.apiGet("history", { page: number });
    storage(current.storage);
    byId("history-count").textContent = "共 " + current.count + " 份";
    byId("history-index").textContent = current.pages ? current.page + " / " + current.pages : "";
    byId("history-prev").disabled = number <= 1;
    byId("history-next").disabled = number >= current.pages;
    list.replaceChildren();
    if (!current.items.length) {
      clearVideo();
      byId("record-content").hidden = true;
      list.append(node("p", "还没有记录。生成谱面后会在这里显示。", "explain"));
      note("选择生成记录后，可查看 TJA 或重渲染视频。");
      return;
    }
    for (const item of current.items) {
      const button = node("button", "", "history-row");
      button.type = "button";
      button.dataset.id = item.id;
      const audio = item.has_audio ? "有配乐" : item.audio_name ? "无本地配乐" : "纯鼓点";
      button.append(node("span", "#" + item.id, "record-id"), node("strong", item.title),
        node("span", audio, item.has_audio ? "cached" : "hint"),
        node("small", [new Date(item.created).toLocaleString("zh-CN", { hour12: false }),
          sources[item.source] || "聊天", item.course + " ★" + item.level, item.bpm + " BPM", item.hits + " 打"].join(" · ")));
      button.addEventListener("click", () => run("正在读取谱面…", () => select(item, true)));
      list.append(button);
    }
    await select((preserve && current.items.find(item => item.id === selected?.id)) || current.items[0]);
  }

  const refresh = number => run("正在读取生成记录…", () => load(number));
  byId("refresh-history").onclick = () => refresh(1);
  byId("history-prev").onclick = () => refresh(current.page - 1);
  byId("history-next").onclick = () => refresh(current.page + 1);
  byId("record-tja").onclick = () => downloadTja(byId("record-preview").textContent, "chart-" + selected.id + ".tja");
  byId("record-audio").onclick = () => run("正在读取配乐…", async () => {
    await bridge.download("history/audio", { id: selected.id }, selected.audio_name);
    note("已下载配乐。试打时请与 TJA 放在同一目录。");
  });
  byId("record-render").onclick = () => run("正在重渲染，长曲需要一些时间…", async () => {
    clearVideo();
    const data = await bridge.apiPost("history/render", { id: selected.id });
    videoUrl = videoBlobUrl(data.video_mp4);
    video.src = link.href = videoUrl;
    link.download = "chart-" + selected.id + ".mp4";
    video.hidden = link.hidden = false;
    note(data.drums_only ? "纯鼓点视频已生成。" : "视频已生成，可预览或下载。");
  });

  limit.oninput = () => {
    byId("save-limit").disabled = !limit.validity.valid || limit.valueAsNumber === current?.storage.limit_mb;
  };
  byId("limit-form").onsubmit = event => {
    event.preventDefault();
    const next = limit.valueAsNumber;
    const expected = current.storage.limit_mb;
    const save = () => run("正在保存空间上限…", async () => {
      await bridge.apiPost("history/limit", { limit_mb: next, expected });
      await load(current.page, true);
      note("已将存档上限设为 " + next + " MiB。");
    });
    if (next >= expected) return save();
    byId("limit-warning").textContent = "将上限降低到 " + next
      + " MiB 后，超额的旧配乐会立即删除，原消息过期后可能无法取回。TJA 和编号都会保留。";
    dialog.returnValue = "";
    dialog.onclose = () => { if (dialog.returnValue === "confirm") save(); };
    dialog.showModal();
  };
  return () => refresh(1);
}
