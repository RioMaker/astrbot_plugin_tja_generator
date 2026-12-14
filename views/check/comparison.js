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
const chart = byId("score-chart");
let activeId;
let pair = [];
let available = [];
let report;

function element(tag, className, text = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}

function initialPair(active, versions) {
  const current = versions.find((v) => v.id === active) || versions[0];
  // Prefer the same color model so changes in size and timing stand out.
  const peer = versions.find((v) => v.adaptive !== current.adaptive &&
    v.hashes.palette === current.hashes.palette && v.hashes.gru === current.hashes.gru)
    || versions.find((v) => v.id !== current.id);
  return current.adaptive ? [peer.id, current.id] : [current.id, peer.id];
}

function metric(key, label, scores, versions) {
  const group = element("div", "metric");
  group.dataset.metric = key;
  const bars = element("div", "bars");
  const points = scores.map((score) => {
    const value = score?.[key];
    return Number.isFinite(value) && value >= 0 && value <= 1 ? Math.round(value * 10000) : null;
  });
  const description = [label];
  points.forEach((value, i) => {
    const display = value === null ? "—" : (value / 100).toFixed(2);
    const bar = element("div", i === 0 ? "bar series-a" : "bar series-b");
    bar.style.setProperty("--score", (value ?? 0) / 100 + "%");
    bar.append(element("span", "bar-label", display));
    bars.append(bar);
    description.push(versions[i].name + (value === null ? "暂无数据" : " " + display + "%"));
  });
  // Subtract displayed values so the two labels always agree with the printed gap.
  const diff = points.includes(null) ? null : points[1] - points[0];
  const change = diff === null ? "—" : diff === 0 ? "持平" : (diff > 0 ? "+" : "") + (diff / 100).toFixed(2);
  const direction = diff > 0 ? " gain" : diff < 0 ? " loss" : "";
  group.append(bars, element("strong", "metric-label", label), element("span", "gap" + direction, change));
  if (diff !== null) description.push(diff === 0 ? change : "差值 " + change + " 个百分点");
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

function draw() {
  [base.value, target.value] = pair;
  const versions = pair.map((id) => available.find((v) => v.id === id));
  const timing = report.timing;
  chart.replaceChildren(
    plot("谱面生成", report.windows + " 个片段 · 已知 BPM 和偏移", chartMetrics,
      pair.map((id) => report.versions[id]), versions),
    plot("自动判拍 F1", timing ? timing.groups + " 组 × " + timing.beats + " 拍 · ±" + timing.tolerance_ms + " ms" : "",
      timingMetrics, versions.map((v) => timingScores(report, v)), versions),
  );
}

export function renderComparison(catalog, data) {
  report = data;
  available = (catalog?.versions ?? []).filter((v) => data?.versions?.[v.id]);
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
  if (activeId !== catalog.active || pair.some((id) => !available.some((v) => v.id === id))) {
    pair = initialPair(catalog.active, available);
    activeId = catalog.active;
  }
  for (const select of [base, target]) {
    select.replaceChildren(...available.map((v) => new Option(v.name, v.id)));
  }
  draw();
}

for (const [i, select] of [base, target].entries()) {
  select.addEventListener("change", () => {
    if (select.value === pair[1 - i]) pair.reverse();
    else pair[i] = select.value;
    draw();
  });
}

byId("compare-swap").addEventListener("click", () => {
  pair.reverse();
  draw();
});
