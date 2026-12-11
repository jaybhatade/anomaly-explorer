"use strict";

const $ = (id) => document.getElementById(id);
const INDEX_AXIS = "__index__";
const COLORS = { normal: "#6b8796", anomaly: "#d8442b", ink: "#17252d", grid: "#e3e9ec" };
const DEBOUNCE_MS = 250;

// null features means "dataset just changed: take defaults from the server".
const state = { sample: null, file: null, features: null, x: null, y: null };
let debounceTimer = null;
let inFlight = null;

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function setStatus(message, isError = false) {
  const node = $("status");
  node.textContent = message;
  node.classList.toggle("error", isError);
}

// ---------- requests ----------
function buildForm(extra = {}) {
  const form = new FormData();
  if (state.file) form.append("file", state.file);
  else form.append("sample", state.sample);
  form.append("contamination", $("contamination").value);
  form.append("n_estimators", $("n_estimators").value);
  (state.features || []).forEach((f) => form.append("features", f));
  if (state.x) form.append("x", state.x);
  if (state.y) form.append("y", state.y);
  Object.entries(extra).forEach(([k, v]) => form.append(k, v));
  return form;
}

async function run() {
  if (!state.file && !state.sample) return;
  if (inFlight) inFlight.abort(); // drop stale requests while a slider is dragged
  inFlight = new AbortController();
  setStatus("Running…");
  try {
    const res = await fetch("/api/detect", { method: "POST", body: buildForm(), signal: inFlight.signal });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "The server could not process this request.");
    render(data);
    setStatus("");
  } catch (err) {
    if (err.name !== "AbortError") setStatus(err.message, true);
  }
}

function scheduleRun() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(run, DEBOUNCE_MS);
}

async function downloadResults() {
  const res = await fetch("/api/detect", { method: "POST", body: buildForm({ format: "csv" }) });
  if (!res.ok) return setStatus("Could not export results.", true);
  const url = URL.createObjectURL(await res.blob());
  const link = Object.assign(document.createElement("a"), { href: url, download: "anomaly_results.csv" });
  link.click();
  URL.revokeObjectURL(url);
}

// ---------- dataset selection ----------
function useDataset({ sample = null, file = null }) {
  Object.assign(state, { sample, file, features: null, x: null, y: null });
  $("source-name").textContent = file ? file.name : sample;
  document.querySelectorAll("#sample-list button").forEach((b) =>
    b.setAttribute("aria-checked", String(!file && b.dataset.name === sample)));
  run();
}

function renderSamples(samples) {
  const list = $("sample-list");
  samples.forEach(({ name, description }) => {
    const button = make("button");
    button.type = "button";
    button.setAttribute("role", "radio");
    button.dataset.name = name;
    button.append(make("span", name), make("small", description));
    button.addEventListener("click", () => useDataset({ sample: name }));
    list.append(button);
  });
}

// ---------- controls built from the dataset ----------
function fillSelect(select, options, selected) {
  select.replaceChildren(...options.map(([value, label]) => {
    const opt = make("option", label);
    opt.value = value;
    opt.selected = value === selected;
    return opt;
  }));
}

function renderColumnControls(data) {
  $("columns-section").hidden = false;
  const chips = $("feature-list");
  chips.replaceChildren(...data.columns.map((col) => {
    const label = make("label");
    const box = make("input");
    box.type = "checkbox";
    box.value = col;
    box.checked = state.features.includes(col);
    label.append(box, col);
    return label;
  }));
  const columnOptions = data.columns.map((c) => [c, c]);
  fillSelect($("x-axis"), [[INDEX_AXIS, "Row number"], ...columnOptions], state.x);
  fillSelect($("y-axis"), columnOptions, state.y);
}

// ---------- rendering ----------
const axisLabel = (name) => (name === INDEX_AXIS ? "Row number" : name);
const pick = (values, indices) => indices.map((i) => values[i]);

function baseLayout(extra) {
  return {
    margin: { l: 55, r: 20, t: 20, b: 50 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Instrument Sans, system-ui, sans-serif", color: COLORS.ink },
    legend: { orientation: "h", y: 1.1 },
    ...extra,
  };
}

function drawScatter(data) {
  const { points } = data;
  const all = points.row.map((_, i) => i);
  const normal = all.filter((i) => !points.anomaly[i]);
  const flagged = all.filter((i) => points.anomaly[i]);
  const trace = (name, idx, marker) => ({
    type: "scattergl", mode: "markers", name: `${name} (${idx.length})`,
    x: pick(points.x, idx), y: pick(points.y, idx),
    customdata: idx.map((i) => [points.row[i], points.score[i]]),
    hovertemplate: "Row %{customdata[0]}<br>Anomaly score %{customdata[1]:.3f}<extra></extra>",
    marker,
  });
  Plotly.react("scatter", [
    trace("Normal", normal, { color: COLORS.normal, size: 6, opacity: 0.6 }),
    trace("Anomaly", flagged, { color: COLORS.anomaly, size: 10, symbol: "diamond", line: { color: "#fff", width: 1 } }),
  ], baseLayout({
    xaxis: { title: axisLabel(data.x), gridcolor: COLORS.grid, zeroline: false },
    yaxis: { title: axisLabel(data.y), gridcolor: COLORS.grid, zeroline: false },
  }), { responsive: true, displaylogo: false });
}

function drawHistogram(data) {
  const { score, anomaly } = data.points;
  const lo = Math.min(...score), hi = Math.max(...score);
  const bins = { start: lo, end: hi, size: (hi - lo) / 40 || 1 };
  const trace = (name, flag, color) => ({
    type: "histogram", name, x: score.filter((_, i) => anomaly[i] === flag),
    xbins: bins, marker: { color }, hovertemplate: "Score %{x}<br>%{y} rows<extra></extra>",
  });
  Plotly.react("hist", [trace("Normal", false, COLORS.normal), trace("Anomaly", true, COLORS.anomaly)],
    baseLayout({
      barmode: "stack",
      xaxis: { title: "Anomaly score", gridcolor: COLORS.grid },
      yaxis: { title: "Rows", gridcolor: COLORS.grid },
      shapes: [{ type: "line", x0: data.threshold, x1: data.threshold, yref: "paper", y0: 0, y1: 1,
                 line: { color: COLORS.ink, width: 1.5, dash: "dash" } }],
      annotations: [{ x: data.threshold, y: 1, yref: "paper", text: "Cut-off", showarrow: false, xanchor: "left", xshift: 4 }],
    }), { responsive: true, displaylogo: false });
}

function drawTable(data) {
  const table = $("top-table");
  const head = make("tr");
  ["Row", ...data.features, "Score"].forEach((h) => head.append(make("th", h)));
  const rows = data.top.map((r) => {
    const tr = make("tr");
    tr.append(make("td", r.row));
    data.features.forEach((f) => tr.append(make("td", r.values[f])));
    tr.append(make("td", r.score.toFixed(3), "score"));
    return tr;
  });
  table.replaceChildren(make("thead"), make("tbody"));
  table.tHead.append(head);
  table.tBodies[0].append(...rows);
}

function drawSummary({ summary }) {
  const pct = ((summary.anomalies / summary.rows) * 100).toFixed(1);
  const node = $("summary");
  node.replaceChildren(
    make("b", `${summary.anomalies} anomalies`),
    ` among ${summary.rows.toLocaleString()} rows (${pct}%).`,
    ...(summary.dropped_rows ? [` ${summary.dropped_rows} rows with missing values were skipped.`] : []),
  );
}

function render(data) {
  if (state.features === null) {
    Object.assign(state, { features: data.features, x: data.x, y: data.y });
    renderColumnControls(data);
  }
  drawSummary(data);
  drawScatter(data);
  drawHistogram(data);
  drawTable(data);
  $("download-btn").disabled = false;
}

// ---------- wiring ----------
function bindSlider(id, format) {
  const input = $(id);
  const update = () => { $(`${id}-value`).textContent = format(input.value); };
  input.addEventListener("input", () => { update(); scheduleRun(); });
  update();
}

function bindControls() {
  bindSlider("contamination", (v) => `${(v * 100).toFixed(1)}%`);
  bindSlider("n_estimators", (v) => v);

  $("feature-list").addEventListener("change", (e) => {
    const checked = [...document.querySelectorAll("#feature-list input:checked")].map((i) => i.value);
    if (checked.length === 0) { e.target.checked = true; return; } // keep at least one feature
    state.features = checked;
    scheduleRun();
  });
  $("x-axis").addEventListener("change", (e) => { state.x = e.target.value; scheduleRun(); });
  $("y-axis").addEventListener("change", (e) => { state.y = e.target.value; scheduleRun(); });
  $("download-btn").addEventListener("click", downloadResults);

  const input = $("file-input"), zone = $("dropzone");
  input.addEventListener("change", () => input.files[0] && useDataset({ file: input.files[0] }));
  ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (e) => e.dataTransfer.files[0] && useDataset({ file: e.dataTransfer.files[0] }));
}

async function init() {
  bindControls();
  const samples = await (await fetch("/api/samples")).json();
  renderSamples(samples);
  useDataset({ sample: samples[0].name });
}

init().catch(() => setStatus("Could not load example datasets.", true));
