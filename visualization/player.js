const byId = (id) => document.getElementById(id);
const palette = ["#168075", "#be5428", "#5c6dc5", "#a54b86", "#647c28", "#1677a2"];
const color = (index) => palette[index % palette.length];
const scene = byId("scene");
const timeline = byId("timeline");
const chartRoot = byId("charts");
const orientationRoot = byId("orientation-chart");
const opacitySlider = byId("payload-opacity");
const publishedReplayRoot = "https://arloe-rgb.github.io/payload-transport-visualization/";
let data, diagnostics, time, index, playing = false, lastFrame, frameRequest;
let charts = [];
let scene3D;
const datasetMenu = byId("dataset");
let replayRequest = 0;

function canvasSize(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function validate(replay) {
  const {payload, time: samples, forceLimits} = replay;
  const vector = (row, size) => Array.isArray(row) && row.length === size && row.every(Number.isFinite);
  if (replay.version !== 1 || !Array.isArray(samples) || !samples.length ||
      !samples.every((t, i) => Number.isFinite(t) && (!i || t > samples[i - 1]))) {
    throw new Error("Expected a version 1 replay with increasing timestamps.");
  }
  const count = payload?.attachments?.length;
  if (!(count > 0) || ![payload.width, payload.height].every((n) => Number.isFinite(n) && n > 0) ||
      !Array.isArray(payload.attachments) || !payload.attachments.every((p) => vector(p, 2)) ||
      !vector(forceLimits, count) || !forceLimits.every((n) => n > 0)) {
    throw new Error("Payload dimensions, attachment points, or force limits are invalid.");
  }
  for (const [key, size] of Object.entries({
    state: 6, reference: 6, u: 2 * count, lambda: 3, gradientU: 2 * count, gradientLambda: 3,
  })) {
    if (["lambda", "gradientU", "gradientLambda"].includes(key) && replay[key] === undefined) continue;
    if (!Array.isArray(replay[key]) || replay[key].length !== samples.length ||
        !replay[key].every((row) => vector(row, size))) {
      throw new Error(`Invalid or missing replay history: ${key}.`);
    }
  }
}

function validateDiagnostics(replay, extra) {
  if (!extra || typeof extra !== "object" || Array.isArray(extra)) {
    throw new Error("Invalid browser diagnostics.");
  }
  const vector = (row, size) => Array.isArray(row) && row.length === size &&
    row.every((value) => value === null || Number.isFinite(value));
  const n = replay.forceLimits.length;
  for (const [key, size] of Object.entries({
    forceAnglesDeg: n, predictedState: 6, parameterRatios: 2, parameterRatioRates: 2,
    commandedAcceleration: 3, estimatedAcceleration: 3, predictorAcceleration: 3, feedforward: 2 * n + 3,
  })) {
    const rows = extra[key];
    if (rows !== undefined && (!Array.isArray(rows) || rows.length !== replay.time.length ||
        !rows.every((row) => vector(row, size)))) {
      throw new Error(`Invalid browser diagnostic history: ${key}.`);
    }
  }
  for (const key of ["nominalParameters", "trueParameters"]) {
    if (extra[key] !== undefined && !vector(extra[key], 2)) {
      throw new Error(`Invalid browser diagnostic values: ${key}.`);
    }
  }
}

function locate(t) {
  let lo = 0;
  let hi = data.time.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (data.time[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function interpolate(rows) {
  const next = Math.min(index + 1, rows.length - 1);
  if (next === index) return rows[index];
  const fraction = (time - data.time[index]) / (data.time[next] - data.time[index]);
  return rows[index].map((value, j) => value + fraction * (rows[next][j] - value));
}

function seek(t) {
  time = Math.max(data.time[0], Math.min(data.time.at(-1), t));
  index = locate(time);
  timeline.value = index;
  timeline.setAttribute("aria-valuetext", `${time.toFixed(2)} seconds`);
  byId("clock").textContent = `${time.toFixed(2)} s`;
  drawScene();
  for (const chart of charts) updateCursor(chart);
}

function pause() {
  playing = false;
  cancelAnimationFrame(frameRequest);
  lastFrame = undefined;
  byId("play").textContent = "Play";
}

function frame(now) {
  if (!playing) return;
  if (lastFrame !== undefined) seek(time + (now - lastFrame) / 1000 * Number(byId("speed").value));
  lastFrame = now;
  if (time >= data.time.at(-1)) pause();
  else frameRequest = requestAnimationFrame(frame);
}

function drawScene() {
  if (!data) return;
  const pose = interpolate(data.state);
  const [x, z, theta] = pose;
  byId("pose-x").textContent = `${x.toFixed(2)} m`;
  byId("pose-z").textContent = `${z.toFixed(2)} m`;
  byId("pose-theta").textContent = `${theta.toFixed(3)} rad`;
  if (!scene3D) return;

  const setting = (id, fallback) => {
    const input = byId(id);
    return input.validity.valid && input.valueAsNumber > 0 ? input.valueAsNumber : fallback;
  };
  const next = Math.min(index + 1, data.time.length - 1);
  const fraction = next === index ? 0 : (time - data.time[index]) / (data.time[next] - data.time[index]);
  const visible = Object.fromEntries(["reference", "actual", "forces", "cables", "labels"].map((layer) =>
    [layer, byId(`show-${layer}`).checked]));
  scene3D.update({
    pose, index, fraction, time, visible,
    reference: interpolate(data.reference), forces: interpolate(data.u),
    cableLength: setting("cable-length", 1.6), arrowScale: setting("force-scale", 0.18),
    payloadOpacity: opacitySlider.valueAsNumber / 100,
  });
}

function updateCursor(chart) {
  if (!chart.width) return;
  if (chart.spatial) {
    const [x, z] = interpolate(data.state);
    chart.cursor.style.left = `${chart.xAt(x)}px`;
    chart.cursor.style.top = `${chart.yAt(z)}px`;
    return;
  }
  const elapsed = data.time.at(-1) - data.time[0];
  const fraction = elapsed ? (time - data.time[0]) / elapsed : 0;
  chart.cursor.style.left = `${chart.left + fraction * chart.width}px`;
}

function renderChart(chart) {
  const {ctx, width, height} = canvasSize(chart.canvas);
  if (width < 80 || height < 40) return;
  const left = 49, right = width - 13, top = 10, bottom = height - 25;
  chart.left = left;
  chart.width = right - left;
  let xMin = chart.spatial ? Infinity : data.time[0];
  let xMax = chart.spatial ? -Infinity : data.time.at(-1);
  let yMin = Infinity, yMax = -Infinity;
  for (const {values, xValues} of chart.series) {
    for (let i = 0; i < values.length; i++) {
      const x = xValues[i], y = values[i];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (chart.spatial) {
        xMin = Math.min(xMin, x);
        xMax = Math.max(xMax, x);
      }
      yMin = Math.min(yMin, y);
      yMax = Math.max(yMax, y);
    }
  }
  const noSamples = yMin === Infinity;
  if (noSamples) yMin = yMax = 0;
  const padding = yMax === yMin ? Math.max(Math.abs(yMax) * 0.1, 0.1) : (yMax - yMin) * 0.07;
  yMin -= padding;
  yMax += padding;
  if (chart.spatial) {
    // Match horizontal and vertical scale so a meter has the same length on both axes.
    const xCenter = (xMin + xMax) / 2, yCenter = (yMin + yMax) / 2;
    const scale = Math.max(1.14 * (xMax - xMin) / chart.width, (yMax - yMin) / (bottom - top));
    const halfWidth = scale * chart.width / 2, halfHeight = scale * (bottom - top) / 2;
    xMin = xCenter - halfWidth;
    xMax = xCenter + halfWidth;
    yMin = yCenter - halfHeight;
    yMax = yCenter + halfHeight;
  }
  const xAt = (value) => left + (value - xMin) / (xMax - xMin || 1) * chart.width;
  const yAt = (value) => bottom - (value - yMin) / (yMax - yMin) * (bottom - top);
  chart.xAt = xAt;
  chart.yAt = yAt;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#536a72";
  ctx.strokeStyle = "#d9e3e0";
  ctx.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) {
    const value = yMin + tick / 4 * (yMax - yMin);
    const y = yAt(value);
    const x = left + tick / 4 * chart.width;
    const xValue = xMin + tick / 4 * (xMax - xMin);
    ctx.beginPath();
    ctx.moveTo(left, y); ctx.lineTo(right, y);
    ctx.moveTo(x, top); ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(Number(value.toPrecision(3)).toString(), left - 5, y + 3);
    ctx.textAlign = tick === 4 ? "right" : tick === 0 ? "left" : "center";
    ctx.fillText(`${Number(xValue.toFixed(2))} ${chart.spatial ? "m" : "s"}`, x, bottom + 16);
  }
  if (noSamples) {
    ctx.textAlign = "center";
    ctx.fillText("No defined samples", (left + right) / 2, (top + bottom) / 2);
  }
  for (const {values, xValues, tint, dashed, strokeWidth = 1.65} of chart.series) {
    ctx.strokeStyle = tint;
    ctx.lineWidth = strokeWidth;
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath();
    let connected = false;
    values.forEach((value, i) => {
      if (!Number.isFinite(xValues[i]) || !Number.isFinite(value)) {
        connected = false;
        return;
      }
      const x = xAt(xValues[i]), y = yAt(value);
      if (connected) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      connected = true;
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }
  updateCursor(chart);
}

const chartObserver = new ResizeObserver((entries) => {
  for (const {target} of entries) {
    const chart = charts.find(({canvas}) => canvas === target);
    if (chart) renderChart(chart);
  }
});

function chartGroups() {
  const component = (rows, i) => rows.map((row) => row[i]);
  const series = (label, values, tint, dashed = false, xValues = data.time) =>
    ({label, values, tint, dashed, xValues});
  const level = (label, value) => series(label, data.time.map(() => value), "#536a72", true);
  const zero = level("Zero", 0);
  const perUav = (makeSeries) => data.forceLimits.map((limit, i) => makeSeries(i, limit)).flat();
  const forces = (axis) => perUav((i) => series(`UAV ${i + 1}`, component(data.u, 2 * i + axis), color(i)));
  const forceComponents = (rows) => perUav((i) => [
    series(`UAV ${i + 1} x`, component(rows, 2 * i), color(i)),
    series(`UAV ${i + 1} z`, component(rows, 2 * i + 1), color(i), true),
  ]);
  const axisComponents = (rows, labels = ["X", "Z", "Pitch"]) =>
    labels.map((label, i) => series(label, component(rows, i), color(i)));
  const stateLabels = [
    "X position (m)", "Z position (m)", "Pitch (rad)",
    "X velocity (m/s)", "Z velocity (m/s)", "Pitch rate (rad/s)",
  ];
  const accelerationLabels = ["X acceleration (m/s²)", "Z acceleration (m/s²)", "Pitch acceleration (rad/s²)"];
  const {
    predictedState, parameterRatios, parameterRatioRates, nominalParameters, trueParameters,
    commandedAcceleration, estimatedAcceleration, predictorAcceleration, feedforward,
  } = diagnostics;
  const stateSources = [["Actual", data.state], ["Reference", data.reference]];
  if (predictedState) stateSources.push(["Predicted", predictedState]);
  const track = stateLabels.map((label, i) => [label, stateSources.map(([name, rows], j) =>
    series(name, component(rows, i), color(j), j === 1))]);
  track.push(["X–Z path (m)", stateSources.map(([name, rows], j) =>
    series(name, component(rows, 1), color(j), j === 1, component(rows, 0))), true]);

  const forceAngles = diagnostics.forceAnglesDeg ?? data.u.map((row, sample) => {
    const theta = data.state[sample][2];
    return data.forceLimits.map((_, i) => {
      const x = row[2 * i], z = row[2 * i + 1], length = Math.hypot(x, z);
      if (length === 0) return null;
      const cosine = (-Math.sin(theta) * x + Math.cos(theta) * z) / length;
      return Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI;
    });
  });
  const norm = (key) => data[key].map((row) => Math.hypot(...row));
  const residualLabels = commandedAcceleration ? accelerationLabels : ["X", "Z", "Pitch"];
  const forceCount = 2 * data.forceLimits.length;
  const groups = [
    ["Payload tracking", track],
    ["Control allocation", [
      ["Force magnitude (N)", perUav((i, limit) => [
        series(`UAV ${i + 1}`, data.u.map((row) => Math.hypot(row[2 * i], row[2 * i + 1])), color(i)),
        series(`UAV ${i + 1} limit`, data.time.map(() => limit), color(i), true),
      ])],
      ["Horizontal force Fx (N)", forces(0)],
      ["Vertical force Fz (N)", forces(1)],
      ["Force angle to payload normal (°)", perUav((i) =>
        series(`UAV ${i + 1}`, component(forceAngles, i), color(i)))],
    ]],
    ["Optimization dynamics", [
      ["Decision variables u (N)", forceComponents(data.u)],
      data.lambda && ["Equality multipliers λ", axisComponents(data.lambda)],
      data.gradientU && ["Control gradient components ∇ᵤℒ", [...forceComponents(data.gradientU), zero]],
      data.gradientLambda && [commandedAcceleration ? "Acceleration constraint residuals" : "Multiplier gradient components ∇λℒ",
        [...axisComponents(data.gradientLambda, residualLabels), zero]],
      data.gradientU && ["Gradient norm ‖∇ᵤℒ‖₂", [series("Control gradient", norm("gradientU"), palette[0])]],
      data.gradientLambda && ["Gradient norm ‖∇λℒ‖₂", [series("Multiplier gradient", norm("gradientLambda"), palette[1])]],
      feedforward && ["Adaptive feedforward for force gradients",
        [...forceComponents(feedforward), zero]],
      feedforward && ["Adaptive feedforward for constraint residuals",
        [...axisComponents(feedforward.map((row) => row.slice(forceCount))), zero]],
    ].filter(Boolean)],
  ];

  if (predictedState) {
    groups.push(["Prediction error", stateLabels.map((label, i) => [
      label, [series("Measured − predicted", data.state.map((row, j) => {
        const predicted = predictedState[j][i];
        return Number.isFinite(predicted) ? row[i] - predicted : null;
      }), palette[0]), zero],
    ])]);
  }
  if (parameterRatios) {
    const parameters = ["Mass", "Pitch inertia"];
    const estimates = ["Estimated mass (kg)", "Estimated pitch inertia (kg·m²)"];
    const plots = parameters.map((label, i) => [`${label} ratio`, [
      series("Estimate", component(parameterRatios, i), color(i)), level("Nominal", 1),
    ]]);
    if (parameterRatioRates) plots.push(...parameters.map((label, i) => [`${label} ratio rate (1/s)`, [
      series("Projected rate", component(parameterRatioRates, i), color(i)),
    ]]));
    if (nominalParameters) plots.push(...estimates.map((label, i) => {
      const values = component(parameterRatios, i).map((ratio) =>
        ratio === null || ratio === 0 || nominalParameters[i] === null ? null : nominalParameters[i] / ratio);
      const traces = [series("Estimate", values, color(i))];
      if (Number.isFinite(trueParameters?.[i])) traces.push(level("True value", trueParameters[i]));
      return [label, traces];
    }));
    groups.push(["Parameter estimation", plots]);
  }
  const accelerationSources = [
    ["Commanded", commandedAcceleration],
    ["Estimated model", estimatedAcceleration],
    ["Predictor derivative", predictorAcceleration],
  ].filter(([, rows]) => rows);
  if (accelerationSources.length) {
    groups.push(["Acceleration", accelerationLabels.map((label, i) => [label,
      accelerationSources.map(([name, rows], j) => series(name, component(rows, i), color(j), j === 1)),
    ])]);
  }
  return groups;
}

function seekChart(chart, event) {
  if (!chart.width) return;
  const {left, top} = chart.canvas.getBoundingClientRect();
  const x = event.clientX - left;
  pause();
  if (chart.spatial) {
    const z = event.clientY - top;
    let nearest = 0, closest = Infinity;
    for (const [i, [px, pz]] of data.state.entries()) {
      const distance = (chart.xAt(px) - x)**2 + (chart.yAt(pz) - z)**2;
      if (distance < closest) {
        nearest = i;
        closest = distance;
      }
    }
    seek(data.time[nearest]);
    return;
  }
  const fraction = (x - chart.left) / chart.width;
  seek(data.time[0] + fraction * (data.time.at(-1) - data.time[0]));
}

function addChart(parent, label, traces, spatial = false) {
  const card = document.createElement("article");
  card.className = "chart";
  card.innerHTML = "<h3></h3><div class='chart-area'><canvas role='img'></canvas><span class='cursor'></span></div><div class='chart-key'></div>";
  card.firstChild.textContent = label;
  const canvas = card.querySelector("canvas");
  canvas.setAttribute("aria-label", spatial ? label : `${label} over simulation time`);
  const chart = {canvas, cursor: card.querySelector(".cursor"), series: traces, spatial};
  if (spatial) Object.assign(chart.cursor.style, {
    bottom: "auto", width: "8px", height: "8px", borderRadius: "50%",
    transform: "translate(-50%, -50%)", backgroundColor: palette[0],
  });
  const legend = card.querySelector(".chart-key");
  for (const trace of traces) {
    const key = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.color = trace.tint;
    swatch.style.borderTopStyle = trace.dashed ? "dashed" : "solid";
    key.append(swatch, trace.label);
    legend.append(key);
  }
  canvas.addEventListener("click", (event) => seekChart(chart, event));
  parent.append(card);
  charts.push(chart);
  chartObserver.observe(canvas);
}

function buildCharts() {
  chartObserver.disconnect();
  orientationRoot.replaceChildren();
  chartRoot.replaceChildren();
  charts = [];
  addChart(orientationRoot, "Payload orientation (rad)", [
    {label: "Reference θ", values: data.reference.map((row) => row[2]), xValues: data.time,
      tint: "#c76b24", dashed: true, strokeWidth: 5},
    {label: "Actual θ", values: data.state.map((row) => row[2]), xValues: data.time,
      tint: "#007c8f", strokeWidth: 2},
  ]);
  for (const [name, plots] of chartGroups()) {
    const group = document.createElement("section");
    group.className = "chart-group";
    group.innerHTML = "<h2></h2><div class='chart-grid'></div>";
    group.firstChild.textContent = name;
    chartRoot.append(group);
    for (const [label, traces, spatial = false] of plots) {
      addChart(group.lastChild, label, traces, spatial);
    }
  }
}

function load(replay, name, chartDiagnostics = {}) {
  validate(replay);
  validateDiagnostics(replay, chartDiagnostics);
  pause();
  data = replay;
  diagnostics = chartDiagnostics;
  scene3D?.load(data);
  datasetMenu.value = "";
  datasetMenu.dataset.loaded = "";
  byId("empty").hidden = true;
  byId("run-info").textContent = `${data.forceLimits.length} UAVs · ${data.time.length.toLocaleString()} samples`;
  byId("run-info").title = name;
  const hasUavPositions = Array.isArray(data.uav_positions) && data.uav_positions.length === data.time.length;
  byId("cable-length-setting").hidden = hasUavPositions;
  const positionSource = byId("uav-position-source");
  positionSource.hidden = false;
  positionSource.textContent = hasUavPositions
    ? "Using logged UAV positions."
    : "UAV positions are drawn along the logged force directions using the displayed cable length.";
  byId("duration").textContent = `${data.time.at(-1).toFixed(2)} s`;
  timeline.max = data.time.length - 1;
  byId("playback").disabled = false;
  buildCharts();
  seek(data.time[0]);
}

timeline.addEventListener("input", () => { pause(); seek(data.time[Number(timeline.value)]); });
byId("play").addEventListener("click", () => {
  if (playing) return pause();
  if (time >= data.time.at(-1)) seek(data.time[0]);
  playing = true;
  byId("play").textContent = "Pause";
  frameRequest = requestAnimationFrame(frame);
});
byId("restart").addEventListener("click", () => { pause(); seek(data.time[0]); });
for (const [id, delta] of [["back", -1], ["forward", 1]]) {
  byId(id).addEventListener("click", () => {
    pause();
    seek(data.time[Math.max(0, Math.min(data.time.length - 1, index + delta))]);
  });
}
document.querySelectorAll(".layers input").forEach((input) => input.addEventListener("input", drawScene));
opacitySlider.addEventListener("input", () => {
  const percent = `${opacitySlider.value}%`;
  byId("opacity-value").value = percent;
  opacitySlider.setAttribute("aria-valuetext", percent);
});
try {
  scene3D = new ReplayScene(scene);
} catch (error) {
  console.warn("3D scene unavailable", error);
  byId("scene-error").hidden = false;
  byId("camera-controls").disabled = true;
}
byId("camera-view").addEventListener("change", (event) => scene3D?.setView(event.target.value));
byId("camera-reset").addEventListener("click", () => scene3D?.setView(byId("camera-view").value));
byId("camera-follow").addEventListener("change", (event) => scene3D?.setFollow(event.target.checked));

byId("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  const request = ++replayRequest;
  try {
    const replay = JSON.parse(await file.text());
    if (request !== replayRequest) return;
    load(replay, file.name);
  } catch (error) {
    if (request === replayRequest) byId("run-info").textContent = error.message;
  } finally {
    event.target.value = "";
  }
});

async function loadRecordedRun(run) {
  const request = ++replayRequest;
  pause();
  byId("run-info").textContent = "Loading replay…";
  try {
    const response = await fetch(run.file, {cache: "no-cache"});
    if (request !== replayRequest) return;
    if (!run.id && response.status === 404) return showEmpty();
    if (!response.ok) throw new Error(`Could not load ${run.name} (HTTP ${response.status}).`);
    const replay = await response.json();
    if (request !== replayRequest) return;
    load(replay, run.description ? `${run.name} · ${run.description}` : run.name);
    datasetMenu.value = run.id || "";
  } catch (error) {
    if (request !== replayRequest) return;
    if (data) {
      datasetMenu.value = datasetMenu.dataset.loaded || "";
      byId("run-info").textContent = error.message;
    } else showEmpty(error.message);
    return;
  }
  datasetMenu.dataset.loaded = datasetMenu.value;
}

async function initializeReplays() {
  if (location.protocol === "file:") return showEmpty();
  const simulationPage = Boolean(byId("simulation-form"));
  const recordedRuns = byId("recorded-runs");
  const options = {cache: "no-cache"};
  try {
    let catalogBase = document.baseURI;
    let response = await fetch(new URL("datasets/manifest.json", catalogBase), options);
    if (response.status === 404) {
      if (!simulationPage) {
        if (!replayRequest) return loadRecordedRun({name: "replay.json", file: "replay.json"});
        return;
      }
      catalogBase = publishedReplayRoot;
      response = await fetch(new URL("datasets/manifest.json", catalogBase), options);
    }
    if (!response.ok) throw new Error(`Could not load run list (HTTP ${response.status}).`);
    const manifest = await response.json();
    if (manifest.version !== 1 || !Array.isArray(manifest.datasets)) throw new Error("Invalid run list.");
    const runs = new Map();
    for (const run of manifest.datasets) {
      if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(run.id) || run.file !== `datasets/${run.id}.json`) {
        throw new Error("The run list contains an invalid dataset path.");
      }
      runs.set(run.id, {...run, file: new URL(run.file, catalogBase)});
    }
    if (!runs.has(manifest.default)) throw new Error("The run list has no default replay.");
    datasetMenu.append(new Option("Select a recorded run", ""));
    for (const run of runs.values()) {
      datasetMenu.append(new Option(`${run.name} · ${run.duration} s`, run.id));
    }
    datasetMenu.options[0].disabled = true;
    datasetMenu.addEventListener("change", () => {
      const run = runs.get(datasetMenu.value);
      if (run) loadRecordedRun(run);
    });
    recordedRuns.hidden = false;
    if (!simulationPage && !replayRequest) await loadRecordedRun(runs.get(manifest.default));
  } catch (error) {
    if (simulationPage) {
      datasetMenu.replaceChildren(new Option("Catalog unavailable", ""));
      datasetMenu.disabled = true;
      recordedRuns.title = error.message;
      recordedRuns.hidden = false;
    } else if (!replayRequest) showEmpty(error.message);
  }
}

function showEmpty(message = "Open an exported replay JSON to begin.") {
  byId("run-info").textContent = "No replay loaded";
  byId("empty").textContent = message;
  byId("empty").hidden = false;
}

initializeReplays();
