import { changedFields, readFields, renderSettings } from "./controls.js";
import { initHistory } from "./history.js";
import { chartKeys, renderComparison, timingMetrics, timingScores } from "./comparison.js";

const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
const form = document.getElementById("generation-form");
const editor = document.getElementById("editor");
const outputOptions = document.getElementById("output-options");
const outputMp4 = document.getElementById("output-mp4");
const generateButton = document.getElementById("generate");
const checkButton = document.getElementById("check");
const downloadTemplateButton = document.getElementById("download");
const downloadGeneratedButton = document.getElementById("download-generated");
const downloadVideo = document.getElementById("download-video");
const videoResult = document.getElementById("video-result");
const videoPreview = document.getElementById("video-preview");
const previewKind = document.getElementById("preview-kind");
const preview = document.getElementById("preview");
const previewEmpty = document.getElementById("preview-empty");
const generationDetails = document.getElementById("generation-details");
const status = document.getElementById("status");

let schema = {};
let ready = false;
let generated = null;
let videoUrl = null;

const byId = (id) => document.getElementById(id);
const modelPage = byId("model-page");
const modelTab = byId("open-models");
const generatorTab = byId("open-generator");
const historyTab = byId("open-history");
const records = initHistory({ bridge, downloadTja, videoBlobUrl, node });
const confirmPanel = byId("confirm-switch");
const specialist = byId("specialist");
const audioVersionOverride = byId("audio-version-override");
const styleNames = { stamina: "偏体力", balanced: "均衡", complex: "偏复合" };
const bigNames = { off: "关闭", restrained: "克制", natural: "自然", bold: "强调" };
let catalog = null;
let selected = null;
let updatingModels = false;

function activeVersion() {
  return catalog?.versions.find((item) => item.id === catalog.active);
}

function selectedAudioVersion() {
  const override = audioVersionOverride?.value;
  if (override) {
    const found = catalog?.versions.find((item) => item.id === override);
    if (found) return found;
  }
  return activeVersion();
}

function selectedSpecialist() {
  return catalog?.specialists?.find(item => item.code === specialist.value);
}

const dialog = byId("defaults-dialog");
let saved = {};
let previewTimer;
let previewRevision = 0;

function updateAudioVisibility() {
  const mode = form.elements.namedItem("input_mode");
  const audio = mode.value === "audio";
  const version = selectedAudioVersion();
  const extra = selectedSpecialist();
  const standalone = Boolean(extra?.standalone);
  if (audioVersionOverride) {
    byId("audio-version-field").hidden = standalone || !catalog?.versions?.length;
  }
  form.querySelector('[name="input_mode"][value="parameters"] ~ small').textContent = standalone ? extra.name : "First8";
  const speed = form.querySelector('[data-setting="chart.bpm"]');
  if (speed) {
    const range = standalone ? "生成范围 55～240，练习谱推荐 105" : "生成范围 120～240";
    speed.querySelector("small").textContent = range;
    speed.querySelector(".field-name").title = range;
  }
  form.querySelector(".advanced-panel summary span").textContent = standalone ? "温度" : "温度、Top-k、Top-p";
  const base = audio ? "Audio8 " + (version?.name || "") : "First8";
  specialist.options[0].textContent = "主模型 · " + base;
  const gridLabel = form.querySelector('[data-setting="model.subdivision"] .field-name');
  if (gridLabel) gridLabel.textContent = extra ? "基础节奏细分" : "节奏细分";
  byId("specialist-hint").textContent = extra
    ? (standalone ? "" : "沿用 " + base + " 的谱面。") + extra.description
    : "特化模型仅在本页生效，无法存为默认。QQ 用户可在指令里单次选用。";
  const showControls = audio && (standalone || version?.style_controls);
  const adaptive = audio && (standalone || version?.adaptive);
  const follow = adaptive && form.elements.namedItem("model.audio_timing")?.value === "auto";
  const extended = audio && (standalone || Boolean(version?.section_run) || Boolean(version?.joint));
  byId("fit-option").hidden = !extended;
  const beats = form.querySelector('[data-setting="chart.beats"]');
  if (beats) {
    beats.hidden = extended && byId("fit-audio").checked;
    beats.querySelector("small").textContent = extended ? "本次 1～720 拍，默认值最多 32 拍" : "生成 1～32 拍";
  }
  for (const field of form.querySelectorAll('[data-setting="chart.bpm"], [data-setting="chart.offset"]')) {
    field.hidden = Boolean(follow);
    const input = field.querySelector("input");
    if (input) input.disabled = Boolean(follow);
  }
  byId("timing-fields").classList.toggle("following", Boolean(follow));
  byId("audio-fields").hidden = !audio;
  byId("audio-model").textContent = version ? "Audio8 " + version.name.split(" ")[0] +
    (version.adaptive && version.hashes.gru ? " GRU" : "") : "Audio8";
  for (const panel of form.querySelectorAll(".advanced-panel")) panel.hidden = audio;
  const visible = {
    "model.subdivision": !standalone,
    "model.style": !standalone && !audio,
    "model.pressure": !audio && !standalone,
    "model.audio_timing": adaptive,
    "model.audio_big": !standalone && adaptive,
    "model.audio_style": !standalone && showControls,
    "sampling.audio_temperature": showControls,
    "sampling.top_k": !standalone,
    "sampling.top_p": !standalone,
  };
  for (const [key, show] of Object.entries(visible)) {
    const field = form.querySelector('[data-setting="' + key + '"]');
    if (field) field.hidden = !show;
  }
  if (standalone) {
    byId("audio-model").textContent = extra.name;
    byId("audio-version").textContent = "根据速度和音量起伏安排变拍。可用温度调节节奏和配色的随机程度。";
    return;
  }
  byId("audio-version").textContent = version
    ? catalog.warning || (follow
      ? "自动定位首拍并跟随变速。小节内明显的速度突变可对齐到拍。空白模板沿用手动参数。"
      : showControls
      ? "请按音乐填写 BPM 和偏移。固定种子后，可比较不同配色。"
      : "原版采用固定配色。要调风格和温度，请切换模型版本。")
    : "未获取到 Audio8 版本，请到「模型版本」刷新。";
  if (version?.hashes.frontend && !catalog.warning) {
    byId("audio-version").textContent += " R7-D 会先分析原曲的四条音轨和段落，生成时间较长。";
  }
  if (version?.phrase && !catalog.warning) {
    byId("audio-version").textContent += " R10 自动使用 16 分直拍，也可固定为 4、8、16 分。";
  }
  if (version?.section_run && !catalog.warning) {
    byId("audio-version").textContent += version.policy_run
      ? " 超过 8 小节时，按最难的连续 4 小节校准定数。"
      : " R5 在超过 8 小节时按乐段安排疏密，建议使用整曲。";
    const target = Number(form.elements.namedItem("chart.difficulty_constant")?.value);
    const level = Number(form.elements.namedItem("chart.level")?.value);
    if (version.policy_run && target >= 2 && Math.min(Math.floor(target), 10) !== level) {
      byId("audio-version").textContent += " 当前谱头保留 " + level + " 星。外部 AI 回评会受星级影响。";
    }
  }
}

function node(tag, value, cls) {
  const element = document.createElement(tag);
  element.textContent = value;
  if (cls) element.className = cls;
  return element;
}

function renderSections(result) {
  const segments = result?.sections;
  const box = byId("arrangement");
  box.hidden = !segments?.length;
  if (box.hidden) return;
  const peak = Math.max(...segments.map(s => s.nps));
  const levels = { low: "低", mid: "中", high: "高" };
  const rests = segments.reduce((n, s) => n + (s.hits ? 0 : s.last - s.first + 1), 0);
  byId("section-heading").textContent = "乐段分布 · " + segments.length + " 段 · 休止 " + rests + " 小节";
  const graph = byId("intensity");
  const list = byId("section-list");
  graph.replaceChildren();
  list.replaceChildren();
  const plan = result.calibration;
  const note = byId("peak-summary");
  note.hidden = !plan;
  if (plan) {
    note.textContent = "目标 " + plan.target + " · 最难段在第 " + plan.first + "–" + plan.last +
      " 小节，局部估计 " + plan.peak.toFixed(2) + "，每秒 " + plan.peak_nps.toFixed(2) +
      " 打。全谱 " + result.hits + " 打，平均每秒 " + plan.nps.toFixed(2) +
      " 打。主歌和副歌均为推测，局部估计仅供试打参考。";
  }
  for (const s of segments) {
    const range = s.first === s.last ? String(s.first) : s.first + "–" + s.last;
    const role = s.role === "chorus" ? "副歌候选 · " : s.role === "verse" ? "主歌候选 · " : "";
    const value = s.hits ? role + "压力" + levels[s.pressure] + " · " + s.hits + " 打 · " + s.nps.toFixed(2) + " 打/秒 · " + s.fast_pairs + " 对快打"
      : "休止 " + s.seconds.toFixed(2) + " 秒";
    const highlight = plan && s.first <= plan.last && s.last >= plan.first;
    list.append(node("li", range + " 小节 · " + value, highlight ? "peak" : ""));
    const bar = node("span", "", !s.hits ? "rest" : s.pressure);
    if (highlight) bar.classList.add("peak");
    bar.style.flexGrow = String(s.seconds);
    bar.style.height = 100 * s.nps / peak + "%";
    bar.title = range + " 小节 · " + value;
    graph.append(bar);
  }
}

function renderSongScores(report) {
  byId("whole-songs").hidden = !report;
  if (!report) return;
  byId("song-sample").textContent = report.groups + " 个歌曲组 · " + report.charts + " 张谱 · " +
    report.bars.toLocaleString() + " 个有效小节 · 原谱时钟 · 固定 16 分";
  const table = byId("song-table");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const name of ["整曲指标 ↑", "R4 复合", "R5 乐段"]) head.append(node("th", name));
  const body = table.createTBody();
  for (const [key, label] of [["pressure", "起伏相关性"], ["relief", "减压段 F1"],
    ["empty", "曲中空小节 F1"], ["placement", "整体落点 F1"]]) {
    const row = body.insertRow();
    row.append(node("th", label));
    for (const id of ["audio8-r4", "audio8-r5"]) {
      const v = report.versions[id][key];
      row.append(node("td", key === "pressure" ? v.toFixed(3) : (100 * v).toFixed(2) + "%"));
    }
  }
}

function renderDifficulty(report) {
  byId("difficulty-scores").hidden = !report;
  if (!report) return;
  byId("difficulty-sample").textContent = report.charts + " 张原谱 × 11 档定数（4.5～11.1）" +
    " · 每版生成 " + report.total + " 张谱 · 原谱时钟 · 固定 16 分";
  const table = byId("difficulty-table");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const name of ["评测项目", "R2", "R5", "R6"]) head.append(node("th", name));
  const body = table.createTBody();
  for (const [key, label] of [["peak", "最难段估计误差 ↓"], ["clip_grade", "片段 AI 校准误差 ↓"],
    ["v2", "整谱 AI v2 误差 ↓"], ["v3", "整谱 AI v3 误差 ↓"], ["placement", "原谱落点 F1 ↑"]]) {
    const row = body.insertRow();
    row.append(node("th", label));
    for (const id of ["audio8-r2", "audio8-r5", "audio8-r6"]) {
      const v = report.versions[id][key];
      row.append(node("td", key === "placement" ? (100 * v).toFixed(2) + "%" : v.toFixed(3)));
    }
  }
}

function renderScores() {
  const data = byId("score-split").value === "test" ? catalog?.test_benchmark : catalog?.benchmark;
  const table = byId("score-table");
  const sample = byId("score-sample");
  const note = byId("score-note");
  table.replaceChildren();
  note.textContent = "";
  renderComparison(catalog, data);
  renderSongScores(data?.sections);
  renderDifficulty(data?.calibration);
  byId("score-details").hidden = !data?.versions;
  if (!data?.versions) {
    sample.textContent = "";
    return;
  }
  const scores = catalog.versions.map((v) => {
    const score = data.versions[v.id];
    return score && { ...score, ...timingScores(data, v) };
  });
  const reference = scores.find(Boolean);
  const percent = (value) => (value * 100).toFixed(2) + "%";
  sample.textContent = (data.split === "val" ? "验证集" : "测试集") + " · " + data.groups + " 组 · " +
    data.windows + " 个八小节片段 · 固定 " + data.grid + " 分网格 · " +
    styleNames[data.style] + " · 温度 " + data.temperature + " · 起始种子 " + data.seed +
    (data.big_style ? " · R4～R6 大饼" + bigNames[data.big_style] : "");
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
    ["big_f1", "大饼 F1（重合落点）↑"], ["big_all_f1", "大饼 F1（全谱）↑"],
    ["big_rate", "大饼占比"], ["big_near", "大饼紧邻快打"], ["big_repeat", "相邻小节同位大饼"],
    ["note_macro", "四类音符宏 F1 ↑"], ["triple", "三连全对 ↑"],
    ["tv4", "四音分布距离 ↓", (v) => v.toFixed(4)],
    ["rhythm_jsd", "节奏型分布距离 ↓", (v) => v.toFixed(4)],
    ["rhythm_bi_jsd", "拍型转移距离 ↓", (v) => v.toFixed(4)],
    ["bar_repeat", "相邻小节同型率"],
    ["awkward_16th", "孤立弱16分占比"],
    ["switch_rate", "快速段换色率"], ["common", "重合打数", String], ["triples", "可比三连组数", String],
    ["five_correct", "五连全对 / 可比", (n, s) => n + " / " + s.fives],
    ["seven_correct", "七连全对 / 可比", (n, s) => n + " / " + s.sevens],
    ["stamina", "偏体力换色率"], ["balanced", "均衡换色率"], ["complex", "偏复合换色率"],
    ["ordered", "三档递增 / 可调", (n, s) => n + " / " + s.style_windows],
    ...timingMetrics.map(([key, label]) => [key, label + " · 节拍 F1 ↑"]),
  ];
  for (const [key, label, format = percent] of metrics) {
    const row = body.insertRow();
    const th = node("th", label);
    th.scope = "row";
    row.append(th);
    scores.forEach((score, index) => {
      const value = score?.[key];
      const cell = node("td", Number.isFinite(value) ? format(value, score) : "—",
        catalog.versions[index].id === catalog.active ? "current" : "");
      if (chartKeys.has(key) && Number.isFinite(value) && value >= 0 && value <= 1) {
        cell.classList.add("scored");
        cell.style.setProperty("--score", value * 100 + "%");
      }
      row.append(cell);
    });
  }
  note.textContent = (Number.isFinite(reference?.target_switch) ? "人工谱快速段换色率 " + percent(reference.target_switch) + "。" : "") +
    (Number.isFinite(reference?.target_big_rate) ? "人工谱大饼占比 " + percent(reference.target_big_rate) +
      "，紧邻快打 " + percent(reference.target_big_near) + "，相邻小节同位 " + percent(reference.target_big_repeat) +
      "。后两项以片段内除首尾外的大饼为分母，快打指十六分或更快。" : "") +
    (Number.isFinite(reference?.target_bar_repeat) ? "人工谱相邻小节同型率 " + percent(reference.target_bar_repeat) +
      "，孤立弱16分占比 " + percent(reference.target_awkward_16th) + "。" : "") +
    "节奏型与四音分布距离越小越接近人工谱。红蓝和大小只看重合落点，连段要求每个落点都重合。" +
    "三档风格只统计至少有 8 对可调相邻音的片段，按片段平均。原版忽略风格和温度。" +
    "谱面指标使用已知 BPM 和偏移。节拍 F1 单独测自动判拍，横线表示不适用或缺少评分。";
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
  const previousOverride = audioVersionOverride?.value || "";
  if (audioVersionOverride) {
    audioVersionOverride.replaceChildren(
      new Option("跟随当前默认（" + (active?.name || "Audio8") + "）", ""),
    );
    for (const item of data.versions) {
      audioVersionOverride.add(new Option(item.name, item.id));
    }
    if (data.versions.some((item) => item.id === previousOverride)) {
      audioVersionOverride.value = previousOverride;
    }
  }
  const previous = specialist.value;
  const extras = data.specialists || [];
  specialist.replaceChildren(new Option("主模型", ""));
  for (const model of extras) specialist.add(new Option(model.name, model.code));
  if (extras.some(item => item.code === previous)) specialist.value = previous;
  byId("specialist-field").hidden = !extras.length;
  byId("specialist-versions").hidden = !extras.length;
  const specialistList = byId("specialist-list");
  specialistList.replaceChildren();
  for (const model of extras) {
    const card = node("article", "", "release");
    const details = node("details", "");
    details.append(node("summary", "当前版本、训练批次与 SHA-256"),
      node("code", model.version + " · " + model.run), node("code", model.sha256));
    card.append(node("h3", model.name), node("p", model.description), details);
    specialistList.append(card);
  }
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
      (data.default === item.id ? " · 内置默认" : "") + " · " + item.id));
    const details = node("details", "");
    details.append(node("summary", item.phrase ? "推理版本与 SHA-256" : "训练批次与 SHA-256"), node("code", item.run));
    if (item.section_run) details.append(node("code", "乐段 " + item.section_run));
    if (item.policy_run) details.append(node("code", "定数 " + item.policy_run));
    const names = { placement: "落点", color: "音符", palette: "统计", gru: "GRU", sections: "乐段", policy: "定数",
      rhythm: "节奏文法", joint: "联合模型", phrase_recipe: "乐句配置",
      frontend: "分轨与段落", memory_placement: "乐句参考落点", memory_color: "乐句参考配色" };
    for (const [key, hash] of Object.entries(item.hashes)) {
      if (hash) details.append(node("code", (names[key] || key) + " " + hash));
    }
    const button = node(
      "button",
      current ? (data.pinned ? "已固定" : "固定此版本") : "切换至此版本",
    );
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
  else if (!data.benchmark) byId("score-split").value = "test";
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
    if (switchTo && audioVersionOverride) audioVersionOverride.value = "";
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

function openPage(tab) {
  if (updatingModels) return;
  form.hidden = tab !== generatorTab;
  byId("default-actions").hidden = form.hidden;
  modelPage.hidden = tab !== modelTab;
  byId("history-page").hidden = tab !== historyTab;
  for (const item of [generatorTab, modelTab, historyTab]) {
    item.setAttribute("aria-pressed", String(item === tab));
  }
  if (form.hidden) videoPreview.pause();
  if (tab !== historyTab) byId("record-video").pause();
  cancelSwitch();
  if (tab === historyTab) records();
  else if (tab === modelTab) syncModels();
  else if (ready) updateSummary();
}

byId("apply-switch").addEventListener("click", () => syncModels(selected));
byId("cancel-switch").addEventListener("click", cancelSwitch);
byId("refresh-models").addEventListener("click", () => syncModels());
byId("score-split").addEventListener("change", renderScores);
for (const tab of [generatorTab, modelTab, historyTab]) {
  tab.addEventListener("click", () => openPage(tab));
}

function setStatus(message, error = false) {
  status.textContent = message;
  status.toggleAttribute("data-error", error);
}

function setBusy(busy) {
  modelTab.disabled = busy;
  historyTab.disabled = busy;
  editor.disabled = busy || !ready;
  outputOptions.disabled = editor.disabled;
  generateButton.disabled = editor.disabled;
  downloadTemplateButton.disabled = editor.disabled;
  checkButton.disabled = busy;
  downloadGeneratedButton.disabled = busy;
  byId("restore").disabled = editor.disabled;
  byId("save-defaults").disabled = editor.disabled || byId("dirty").hidden;
}

async function runAction(message, action) {
  cancelPreview();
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

function uploadFile(endpoint, file, select) {
  return runAction("正在上传音频…", async () => {
    const uploaded = await bridge.upload(endpoint, file);
    select.add(new Option(uploaded.name, uploaded.reference));
    select.value = uploaded.reference;
    onEdit();
    setStatus("已选中 " + uploaded.name + "。");
  });
}

function currentSettings() {
  return readFields(form, schema);
}

function updateSummary(values = currentSettings()) {
  const { bpm, beats } = values.chart;
  const length = selectedSpecialist()?.standalone ? beats + " 拍" : Math.ceil(beats / 4) + " 小节";
  byId("duration").textContent = values.model.audio_timing === "auto" || !byId("fit-option").hidden && byId("fit-audio").checked
    ? "生成时计算时长" : bpm > 0 && Number.isInteger(beats) && beats > 0
    ? length + "  ·  " + Number((60 * beats / bpm).toFixed(2)) + " 秒"
    : "";
  const custom = values.don_sound.length || values.ka_sound.length;
  byId("sound-summary").textContent = values.video_fps + " FPS · " + (custom ? "自定义音效" : "内置音效");
  generateButton.textContent = outputMp4.checked ? "生成 TJA 和 MP4" : "生成 TJA";
  const dirty = changedFields(values, saved, schema).rows.length > 0;
  byId("dirty").hidden = !dirty;
  byId("save-defaults").disabled = !dirty || editor.disabled;
}

function validateInputs() {
  for (const input of form.querySelectorAll('input[type="number"], input[type="text"]')) {
    if (input.closest("[hidden]")) continue;
    const n = input.valueAsNumber;
    let error = "";
    if (input.name === "chart.difficulty_constant" && n > 0 && n < 2) error = "定数请填 0 或 2.0～11.1。";
    if (input.name === "chart.bpm" && n <= 0) error = "BPM 必须大于 0。";
    input.setCustomValidity(error);
    if (input.validity.valid) continue;
    const details = input.closest("details");
    if (details) details.open = true;
    input.focus();
    input.reportValidity();
    return false;
  }
  return true;
}

function confirmDefaults(save) {
  if (save && !validateInputs()) return;
  const { rows, changes } = changedFields(currentSettings(), saved, schema);
  byId("dialog-title").textContent = save ? "保存为插件默认值？" : "重新载入默认值？";
  byId("dialog-note").textContent = save
    ? "下次打开将使用以下改动。QQ 的 /tja 命令也会沿用相关默认参数。"
    : "将用插件当前保存的设置替换本页的临时修改。已上传的文件会保留。";
  byId("confirm-defaults").textContent = save ? "确认保存" : "确认载入";
  const list = byId("changes");
  list.replaceChildren();
  if (save) {
    for (const [name, text] of rows) list.append(node("dt", name), node("dd", text));
  }
  dialog.returnValue = "";
  dialog.onclose = () => {
    if (dialog.returnValue !== "confirm") return;
    if (!save) return loadSettings();
    return runAction("正在保存默认值…", async () => {
      const data = await bridge.apiPost("settings", { settings: changes, expected: saved });
      saved = data.settings;
      if (!generated) showPreview("空白模板", data.tja);
      updateSummary();
      setStatus("已保存为插件默认值。");
    });
  };
  dialog.showModal();
}

byId("restore").addEventListener("click", () => confirmDefaults(false));
byId("save-defaults").addEventListener("click", () => confirmDefaults(true));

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

  videoUrl = videoBlobUrl(base64);
  videoPreview.src = videoUrl;
  downloadVideo.href = videoUrl;
}

function videoBlobUrl(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
}

const sizeBefore = byId("size-before");
sizeBefore.addEventListener("change", () => {
  for (const note of preview.querySelectorAll(".resized")) {
    note.textContent = sizeBefore.checked ? note.dataset.before : note.dataset.after;
  }
});

function showPreview(title, tja, changedHits = [], addedHits = [], overtakeHits = []) {
  previewKind.textContent = title;
  const changed = new Set(changedHits);
  const added = new Set(addedHits);
  const overtakes = new Set(overtakeHits);
  byId("size-compare").hidden = !changed.size;
  sizeBefore.checked = false;
  let hit = 0;
  const content = document.createDocumentFragment();
  for (const line of tja.trimEnd().split("\n")) {
    const row = node("span", "", "line");
    const colon = line.indexOf(":");
    if (colon > 0) {
      row.append(node("span", line.slice(0, colon + 1), "key"), line.slice(colon + 1));
    } else if (line.startsWith("#")) {
      row.append(node("span", line, "directive"));
    } else if ((changed.size || added.size || overtakes.size) && /^[0-4]+,?$/.test(line)) {
      // A #SCROLL directive can split a measure across multiple lines.
      let start = 0;
      for (let i = 0; i < line.length; i++) {
        if (line[i] === "0" || line[i] === ",") continue;
        const resized = changed.has(hit);
        const inserted = added.has(hit);
        const fast = overtakes.has(hit);
        hit++;
        if (!resized && !inserted && !fast) continue;
        const note = node("mark", line[i], inserted ? "added-hit" : resized ? "resized" : "");
        if (inserted) {
          note.title = "特化模型新增的音符";
        } else if (resized) {
          note.dataset.after = line[i];
          note.dataset.before = String(Number(line[i]) + (line[i] < "3" ? 2 : -2));
          note.title = note.dataset.before + " → " + line[i];
        }
        if (fast) {
          note.classList.add("overtake-hit");
          note.title = "超车加速" + (resized ? " · " + note.title : "");
        }
        row.append(line.slice(start, i), note);
        start = i + 1;
      }
      row.append(line.slice(start));
    } else {
      row.textContent = line;
    }
    content.append(row, "\n");
  }
  preview.replaceChildren(content);
  preview.scrollTop = 0;
  preview.hidden = false;
  previewEmpty.hidden = true;
}

function previewTemplate(report) {
  if (!report.valid) {
    if (!generated) {
      preview.hidden = true;
      previewEmpty.hidden = false;
      previewKind.textContent = "待检查";
    }
    setStatus(report.message, true);
    return;
  }
  generated = null;
  renderSections(null);
  downloadGeneratedButton.hidden = true;
  generationDetails.hidden = true;
  showVideo();
  showPreview("空白模板", report.tja);
  setStatus(report.generation_error || "参数检查通过，可以生成谱面。", Boolean(report.generation_error));
}

function cancelPreview() {
  clearTimeout(previewTimer);
  previewRevision++;
}

function requestParameters(settings) {
  const result = specialist.value ? { settings, specialist: specialist.value } : { settings };
  if (settings.input_mode === "audio" && audioVersionOverride?.value && !selectedSpecialist()?.standalone) {
    result.audio_version = audioVersionOverride.value;
  }
  return result;
}

function onEdit() {
  if (!ready) return;
  updateAudioVisibility();
  const settings = currentSettings();
  updateSummary(settings);
  cancelPreview();
  if (generated) {
    previewKind.textContent = "上次生成";
    setStatus("参数已更改。重新生成可更新预览和下载文件。");
    return;
  }
  previewKind.textContent = "待检查";
  setStatus("正在检查本次参数…");
  const revision = previewRevision;
  previewTimer = setTimeout(async () => {
    try {
      const report = await bridge.apiPost("check", requestParameters(settings));
      if (revision === previewRevision) previewTemplate(report);
    } catch (error) {
      if (revision === previewRevision) setStatus(error.message || "请重试检查参数。", true);
    }
  }, 400);
}

form.addEventListener("input", (event) => {
  if (event.target.type === "file" || event.target === sizeBefore) return;
  event.target.setCustomValidity("");
  onEdit();
});

async function loadSettings() {
  await runAction("正在读取插件设置…", async () => {
    if (!bridge) throw new Error("请从 AstrBot 管理面板侧栏打开「TJA生成器」。");
    const [data, report] = await Promise.all([bridge.apiGet("settings"), bridge.apiGet("check")]);
    schema = data.schema;
    saved = data.settings;
    renderSettings(form, data, uploadFile);
    specialist.value = "";
    if (audioVersionOverride) audioVersionOverride.value = "";
    ready = true;
    updateAudioVisibility();
    updateSummary();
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

checkButton.addEventListener("click", () => {
  if (!ready) return loadSettings();
  if (!validateInputs()) return;
  return runAction("正在检查本次参数…", async () => {
    previewTemplate(await bridge.apiPost("check", requestParameters(currentSettings())));
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generateButton.disabled || !validateInputs()) return;
  const settings = currentSettings();
  await runAction(settings.render_video ? "正在生成谱面和 MP4…" : "正在生成谱面…", async () => {
    const payload = requestParameters(settings);
    if (!byId("fit-option").hidden && byId("fit-audio").checked) payload.fit_audio = true;
    if (settings.input_mode === "audio" && catalog && !payload.audio_version) payload.expected_version = catalog.active;
    generated = await bridge.apiPost("generate", payload);
    if (payload.audio_version && audioVersionOverride.value === payload.audio_version) {
      audioVersionOverride.value = "";
      updateAudioVisibility();
      updateSummary();
    }
    showPreview("已生成", generated.tja, generated.changed_hits, generated.added_hits, generated.overtake_hits);
    const modelName = generated.base_model || generated.meter_units
      ? generated.model_name
      : generated.model_version?.startsWith("audio8-") ? "Audio8 " + (generated.model_name || "") : "First8";
    const additions = generated.added_32 == null ? "" : generated.added_32
      ? " · 绿色标出 " + generated.added_32 + " 处 32 分加打" : " · 本段无合适的 32 分落点";
    const overtakes = !generated.overtake_hits ? "" : generated.overtake_hits.length
      ? " · 蓝色下划线标出 " + generated.overtake_hits.length + " 处超车" : " · 本段无合适的超车位置";
    const colors = generated.color_style ? " · " + styleNames[generated.color_style] + " · 温度 " + generated.temperature : "";
    generationDetails.textContent = modelName + additions + overtakes + colors + " · " + generated.beats + " 拍 · " + generated.hits + " 打 · 种子 " + generated.seed;
    if (generated.meter_units) generationDetails.textContent += " · " + generated.meter_units.length + " 小节";
    renderSections(generated);
    if (generated.sections?.length === 0) generationDetails.textContent += generated.model_version === "audio8-r7-d"
      ? " · R7-D 短段不启用长谱校准"
      : generated.model_version === "audio8-r8"
      ? " · R8 短段不启用长谱校准"
      : " · 短段沿用 R4 复合跟拍";
    if (generated.big_style) {
      const [lo, hi] = generated.bpm_range.map((v) => Number(v.toFixed(2)));
      const tempo = generated.bpm_changes ? lo + "～" + hi + " BPM · 变速 " + generated.bpm_changes + " 次" : lo + " BPM";
      generationDetails.textContent += " · " + tempo + " · OFFSET " + generated.offset +
        " · " + generated.duration.toFixed(2) + " 秒 · 大饼（" + bigNames[generated.big_style] + "）" +
        (generated.big_before != null
          ? " " + generated.big_before + " → " + generated.big_after + "（调整 " + generated.big_changed + " 打）"
          : "");
    }
    generationDetails.title = generated.base_model
      ? modelName + " · 基础模型 " + (generated.base_version?.startsWith("audio8-") ? "Audio8" : "First8")
      : "模型 " + generated.model;
    generationDetails.hidden = false;
    downloadGeneratedButton.hidden = false;
    showVideo(generated.video_mp4);
    const message = generated.video_error
      ? "TJA 已生成。" + generated.video_error
      : "生成完成，可以下载 " + (generated.video_mp4 ? "TJA 和 MP4。" : "TJA。");
    const audioHint = generated.audio_name ? "试打时请把参考音频放在 TJA 同目录。" : "";
    setStatus(message + audioHint + (generated.archive_error || "已存入生成记录。"),
      Boolean(generated.video_error || generated.archive_error));
    if (matchMedia("(max-width: 51rem)").matches) {
      form.querySelector(".preview-panel").scrollIntoView({ block: "nearest" });
    }
  });
});

downloadGeneratedButton.addEventListener("click", () => {
  downloadTja(generated.tja, "chart-generated.tja");
});
downloadTemplateButton.addEventListener("click", () => runAction("正在准备空白 TJA…", async () => {
  const report = await bridge.apiPost("check", { settings: currentSettings() });
  if (!generated) previewTemplate(report);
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
