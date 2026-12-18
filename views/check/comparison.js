// Scores share a scale, but chart generation and tempo detection use different samples.
const chartMetrics = [
  ["onset", "落点 F1"], ["color", "红蓝命中"], ["triple", "三连全对"],
  ["size", "大小命中"], ["big_f1", "大饼 F1"],
];
export const timingMetrics = [
  ["original", "原速"], ["ramp", "模拟渐变速"], ["step", "模拟突变速"],
];
export const chartKeys = new Set([...chartMetrics, ...timingMetrics].map(([key]) => key));

export function timingScores(data, version) {
  return data.timing?.[version.adaptive ? "follow" : "fixed"];
}

const byId = (id) => document.getElementById(id);
const base = byId("compare-base");
const target = byId("compare-target");
const legend = byId("compare-versions");
const chart = byId("score-chart");
let activeId;
let selected = new Set();
let available = [];
let report;

function element(tag, className, text = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}

function matchingPeer(current, versions) {
  if (current.section_run) {
    const parent = versions.find(v => v.adaptive && !v.section_run && v.hashes.gru === current.hashes.gru);
    if (parent) return parent;
  }
  // Prefer the same color model so changes in size and timing stand out.
  return versions.find((v) => v.adaptive !== current.adaptive &&
    v.hashes.palette === current.hashes.palette && v.hashes.gru === current.hashes.gru)
    || versions.find((v) => v.id !== current.id);
}

function metric(key, label, scores, versions) {
  const group = element("div", "metric");
  group.dataset.metric = key;
  const bars = element("div", "bars");
  const points = scores.map((score) => {
    const value = score?.[key];
    return Number.isFinite(value) && value >= 0 && value <= 1 ? Math.round(value * 10000) : null;
  });
  const reference = points[versions.findIndex((v) => v.id === base.value)];
  const description = [label];
  points.forEach((value, i) => {
    const version = versions[i];
    const baseline = version.id === base.value;
    const display = value === null ? "—" : (value / 100).toFixed(2);
    // Differences must agree with the numbers printed on each bar.
    const diff = value === null || reference === null ? null : value - reference;
    const change = baseline ? "基准" : diff === null ? "—" : diff === 0 ? "持平" :
      (diff > 0 ? "+" : "") + (diff / 100).toFixed(2);
    const direction = diff > 0 ? " gain" : diff < 0 ? " loss" : "";
    const entry = element("div", "entry " + version.series + (baseline ? " baseline" : ""));
    entry.dataset.version = version.id;
    entry.style.setProperty("--score", (value ?? 0) / 100 + "%");
    const track = element("div", "track");
    track.append(element("div", "bar"));
    entry.append(element("span", "series-label", version.name), track,
      element("span", "bar-label", display), element("span", "gap" + direction, change));
    bars.append(entry);
    const scoreText = value === null ? "暂无数据" : display + "%";
    const deltaText = baseline || diff === 0 ? change :
      diff === null ? "差值不可用" : "差值 " + change + " 个百分点";
    const summary = [version.name, scoreText, deltaText].join(" · ");
    entry.title = label + " · " + summary;
    description.push(summary);
  });
  group.append(element("strong", "metric-label", label), bars);
  group.setAttribute("role", "img");
  group.setAttribute("aria-label", description.join("，"));
  return group;
}

function plot(title, sample, metrics, scores, versions) {
  const section = element("section", "plot");
  const heading = element("div", "plot-heading");
  heading.append(element("h3", "", title), element("span", "", sample));
  section.append(heading);
  if (scores.every(Boolean)) {
    const body = element("div", "plot-body");
    const grid = element("div", "gridlines");
    grid.setAttribute("aria-hidden", "true");
    for (const value of [100, 75, 50, 25, 0]) grid.append(element("span", "", value));
    body.append(grid);
    for (const [key, label] of metrics) body.append(metric(key, label, scores, versions));
    section.append(body);
  } else {
    section.append(element("p", "explain", "暂无可核对的自动判拍评分。"));
  }
  return section;
}

function fitChart() {
  // Reserve space for the percentage and its signed delta in every column.
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const required = 5 + chartMetrics.length * selected.size * 2.4;
  chart.classList.toggle("columns", chart.clientWidth > Math.max(36, required) * rem);
}

new ResizeObserver(fitChart).observe(chart);

function draw() {
  const versions = available.filter((v) => selected.has(v.id));
  const paired = versions.length === 2;
  byId("compare-all").disabled = versions.length === available.length;
  byId("compare-pair").disabled = paired;
  byId("compare-swap").hidden = !paired;
  byId("target-label").hidden = !paired;
  if (paired) target.value = versions.find((v) => v.id !== base.value).id;
  for (const input of legend.querySelectorAll("input")) {
    const baseline = input.value === base.value;
    input.checked = selected.has(input.value);
    input.disabled = baseline || (paired && input.checked);
    input.parentElement.classList.toggle("baseline", baseline);
    input.parentElement.title = baseline ? "在上方更换基准" :
      input.disabled ? "至少保留两个版本，可在上方更换对比版" : "";
  }
  chart.dataset.count = versions.length;
  fitChart();
  const timing = report.timing;
  chart.replaceChildren(
    plot("谱面生成", report.windows + " 个片段 · 已知 BPM 和偏移", chartMetrics,
      versions.map((v) => report.versions[v.id]), versions),
    plot("自动判拍 F1", timing ? timing.groups + " 组 × " + timing.beats + " 拍 · ±" + timing.tolerance_ms + " ms" : "",
      timingMetrics, versions.map((v) => timingScores(report, v)), versions),
  );
}

export function renderComparison(catalog, data) {
  report = data;
  const showingAll = selected.size === available.length;
  // Assign colors before filtering so a missing score never shifts another version's color.
  available = [...(catalog?.versions ?? [])]
    .sort((a, b) => a.id.localeCompare(b.id, "en", { numeric: true }))
    .map((version, i) => ({ ...version, series: "series-" + (i % 9) }))
    .filter((v) => data?.versions?.[v.id]);
  const empty = byId("comparison-empty");
  byId("comparison").hidden = available.length < 2;
  empty.hidden = available.length >= 2;
  if (available.length < 2) {
    empty.textContent = "可核对评分的版本不足两个，仍可在下方选择模型。";
    chart.replaceChildren();
    return;
  }
  const active = catalog.versions.find((v) => v.id === catalog.active);
  byId("compare-note").textContent = "正在使用 " + active.name +
    (data.versions[active.id] ? "。查看评分不会切换模型。" : "。此版本缺少评分，先对比其他版本。");
  const reset = activeId !== catalog.active;
  activeId = catalog.active;
  const retained = available.filter((v) => selected.has(v.id));
  const visible = reset || showingAll || retained.length < 2 ? available : retained;
  selected = new Set(visible.map((v) => v.id));
  const reference = !reset && selected.has(base.value) ? base.value :
    selected.has(activeId) ? activeId : visible[0].id;
  for (const select of [base, target]) {
    select.replaceChildren(...available.map((v) => new Option(v.name, v.id)));
  }
  base.value = reference;
  legend.replaceChildren(...available.map((v) => {
    const label = element("label", v.series);
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = v.id;
    label.append(input, v.name);
    return label;
  }));
  draw();
}

legend.addEventListener("change", ({ target: input }) => {
  if (input.checked) selected.add(input.value);
  else selected.delete(input.value);
  draw();
});

byId("compare-all").addEventListener("click", () => {
  selected = new Set(available.map((v) => v.id));
  draw();
});

byId("compare-pair").addEventListener("click", () => {
  const current = available.find((v) => v.id === base.value);
  const peer = matchingPeer(current, available.filter((v) => selected.has(v.id)));
  selected = new Set([current.id, peer.id]);
  draw();
});

base.addEventListener("change", () => {
  if (selected.size === 2 && base.value !== target.value) selected = new Set([base.value, target.value]);
  else selected.add(base.value);
  draw();
});

target.addEventListener("change", () => {
  if (target.value === base.value) base.value = [...selected].find((id) => id !== base.value);
  selected = new Set([base.value, target.value]);
  draw();
});

byId("compare-swap").addEventListener("click", () => {
  base.value = target.value;
  draw();
});
