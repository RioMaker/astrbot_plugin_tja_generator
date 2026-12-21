// Keep the persisted schema paths independent of the order of the controls.
const groups = {
  audio: [
    ["audio_files", "参考音频", "上传或选择一首音乐，最多分析前 180 秒。"],
    ["model.audio_timing", "音频节拍"],
  ],
  timing: [
    ["chart.bpm", "速度 BPM", "生成范围 120～240"],
    ["chart.beats", "总拍数", "生成 1～32 拍"],
    ["chart.difficulty_constant", "目标定数", "0 自动，或 2.0～11.1"],
  ],
  chart: [
    ["chart.title", "曲名"],
    ["chart.course", "难度"],
    ["chart.level", "星级（1～10）"],
  ],
  model: [
    ["model.subdivision", "节奏细分"],
    ["model.pressure", "局部压力"],
    ["model.style", "配色倾向"],
    ["model.audio_style", "音频配色"],
    ["sampling.audio_temperature", "配色温度", "0.1～2.0"],
    ["model.audio_big", "大饼风格"],
    ["chart.offset", "偏移 OFFSET（秒）", "首拍晚 0.41 秒，填 -0.41"],
    ["model.seed", "随机种子", "填 -1 每次随机，固定数值可复现"],
  ],
  sampling: [
    ["sampling.temperature", "采样温度", "0.1～2.0"],
    ["sampling.top_k", "Top-k", "0～125，0 不限"],
    ["sampling.top_p", "Top-p", "0.01～1，1 不限"],
  ],
  video: [
    ["video_fps", "视频帧率"],
    ["don_sound", "咚音效"],
    ["ka_sound", "咔音效"],
  ],
  note: [["requirements", "备注", "不参与模型生成。"]],
};

const segments = {
  "model.subdivision": ["自动", "4 分", "8 分", "12 分", "16 分", "24 分", "48 分"],
  "model.pressure": ["低", "中", "高"],
  "model.style": ["偏体力", "偏复合"],
  "model.audio_style": ["偏体力", "均衡", "偏复合"],
  "model.audio_big": ["关闭", "克制", "自然", "强调"],
  "model.audio_timing": ["手动固定", "自动跟拍"],
};
const steps = { "chart.bpm": 1, "chart.beats": 1, "chart.difficulty_constant": 0.1 };
const limits = {
  "chart.bpm": [0, null],
  "chart.beats": [1, 1024],
  "chart.difficulty_constant": [0, 11.1],
  "model.seed": [-1, 4294967295],
  "sampling.top_k": [0, 125],
};
const fileKinds = {
  audio_files: ["audio", "请选择参考音频", "上传音频"],
  don_sound: ["sounds/don", "内置咚音效", "上传咚音效"],
  ka_sound: ["sounds/ka", "内置咔音效", "上传咔音效"],
};

function element(tag, text = "", cls = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

function segmented(path, meta, value, title) {
  const group = element("fieldset", "", "segments");
  group.setAttribute("aria-label", title);
  meta.options.forEach((option, i) => {
    const label = element("label", segments[path][i] ?? meta.labels[i]);
    label.title = meta.labels[i];
    const input = element("input");
    input.type = "radio";
    input.name = path;
    input.value = option;
    input.checked = option === value;
    label.prepend(input);
    group.append(label);
  });
  return group;
}

function stepper(input, title, step) {
  const box = element("div", "", "stepper");
  const button = (direction) => {
    const btn = element("button", direction > 0 ? "+" : "−");
    btn.type = "button";
    btn.setAttribute("aria-label", (direction > 0 ? "增加" : "减少") + title);
    btn.addEventListener("click", () => {
      const value = input.valueAsNumber;
      let next = Number.isFinite(value) ? value + direction * step : Number(input.defaultValue);
      if (input.name === "chart.difficulty_constant" && next > 0 && next < 2) {
        next = direction > 0 ? 2 : 0;
      }
      if (input.name === "chart.bpm" && next <= 0) next = 1;
      if (input.min) next = Math.max(Number(input.min), next);
      if (input.max) next = Math.min(Number(input.max), next);
      input.value = String(Number(next.toFixed(8)));
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    return btn;
  };
  box.append(button(-1), input, button(1));
  return box;
}

function fileControl(select, path, meta, value, files, upload) {
  const [endpoint, placeholder, caption] = fileKinds[path];
  select.add(new Option(placeholder, ""));
  for (const file of files) select.add(new Option(file.name, file.reference));
  if (value?.length === 1) {
    if (!files.some((file) => file.reference === value[0])) {
      select.add(new Option(value[0].split("/").pop() + "（文件缺失）", value[0]));
    }
    select.value = value[0];
  }
  const picker = element("input");
  picker.type = "file";
  picker.hidden = true;
  picker.accept = meta.file_types.map((extension) => "." + extension).join(",");
  const button = element("button", caption);
  button.type = "button";
  button.addEventListener("click", () => picker.click());
  picker.addEventListener("change", async () => {
    const file = picker.files[0];
    if (!file) return;
    picker.value = "";
    await upload(endpoint, file, select);
  });
  const box = element("div", "", "file-controls");
  box.append(select, button, picker);
  return box;
}

function renderField([path, title, hint], meta, value, files, upload) {
  const wrapper = element("div", "", "field");
  wrapper.dataset.setting = path;
  const label = element(segments[path] ? "span" : "label", title, "field-name");
  label.title = meta.hint || meta.description;
  wrapper.append(label);
  if (segments[path]) {
    wrapper.append(segmented(path, meta, value, title));
    return wrapper;
  }

  const select = meta.options || meta.type === "file";
  const input = element(select ? "select" : meta.type === "text" ? "textarea" : "input");
  input.name = path;
  input.id = "setting-" + path.replaceAll(".", "-");
  label.htmlFor = input.id;
  if (meta.type === "file") {
    wrapper.append(fileControl(input, path, meta, value, files, upload));
  } else {
    if (meta.options) {
      meta.options.forEach((option, i) => {
        const blankOnly = path === "chart.course" && !["Oni", "Edit"].includes(option);
        input.add(new Option((meta.labels?.[i] ?? option) + (blankOnly ? " · 仅模板" : ""), option));
      });
    } else if (meta.type === "int" || meta.type === "float") {
      input.type = "number";
      input.inputMode = meta.type === "int" ? "numeric" : "decimal";
      input.step = meta.type === "int" ? "1" : "any";
      input.required = true;
      const [min, max] = limits[path] ?? [meta.slider?.min, meta.slider?.max];
      if (min != null) input.min = min;
      if (max != null) input.max = max;
      input.defaultValue = value ?? meta.default;
    } else if (meta.type === "text") input.rows = 2;
    else {
      input.type = "text";
      input.required = true;
    }
    input.value = value ?? "";
    wrapper.append(steps[path] ? stepper(input, title, steps[path]) : input);
  }
  if (hint) {
    const note = element("small", hint);
    note.id = input.id + "-hint";
    input.setAttribute("aria-describedby", note.id);
    wrapper.append(note);
  }
  return wrapper;
}

export function renderSettings(form, data, upload) {
  form.elements.namedItem("input_mode").value = data.settings.input_mode;
  document.getElementById(data.settings.render_video ? "output-mp4" : "output-tja").checked = true;
  for (const [id, fields] of Object.entries(groups)) {
    const container = document.getElementById(id + "-fields");
    // Keep static controls such as the per-request Audio8 version selector.
    container.querySelectorAll(":scope > [data-setting]").forEach((field) => field.remove());
    for (const field of fields) {
      const [group, key] = field[0].split(".");
      const meta = key ? data.schema[group].items[key] : data.schema[group];
      if (!meta) continue;
      const value = key ? data.settings[group][key] : data.settings[group];
      const files = data.files?.[group] ?? (group === "audio_files" ? data.audio ?? [] : []);
      container.append(renderField(field, meta, value, files, upload));
    }
  }
}

export function readFields(form, schema, prefix = "") {
  const values = {};
  for (const [key, meta] of Object.entries(schema)) {
    const path = prefix + key;
    if (meta.type === "object") {
      values[key] = readFields(form, meta.items, path + ".");
    } else if (path === "render_video") {
      values[key] = document.getElementById("output-mp4").checked;
    } else {
      const input = form.elements.namedItem(path);
      const wrapper = form.querySelector('[data-setting="' + path + '"]');
      if (!input || wrapper?.closest("[hidden]")) continue;
      if (meta.type === "file") values[key] = input.value ? [input.value] : [];
      else if (input.type === "number") values[key] = input.valueAsNumber;
      else values[key] = input.value;
    }
  }
  return values;
}

export function changedFields(settings, saved, schema) {
  const rows = [];
  const changes = {};
  for (const [key, value] of Object.entries(settings)) {
    const meta = schema[key];
    if (meta.type === "object") {
      const nested = changedFields(value, saved[key], meta.items);
      if (nested.rows.length) {
        changes[key] = nested.changes;
        rows.push(...nested.rows);
      }
    } else if (JSON.stringify(value) !== JSON.stringify(saved[key])) {
      changes[key] = value;
      let text = meta.labels?.[meta.options.indexOf(value)] ?? String(value);
      if (meta.type === "file") text = value[0]?.split("/").pop() ?? "留空";
      if (key === "render_video") text = value ? "TJA + MP4" : "仅 TJA";
      rows.push([meta.description, text || "留空"]);
    }
  }
  return { rows, changes };
}
