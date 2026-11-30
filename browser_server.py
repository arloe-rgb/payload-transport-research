"""Run the payload simulation and view its results in a local browser."""

import json
from argparse import ArgumentParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import yaml

from run_simulation import run_simulation


CONFIG_PATH = Path(__file__).with_name("config.yaml")
VIEWER_DIR = CONFIG_PATH.parent / "visualization"
VIEWER_ASSETS = {
    "/style.css": "text/css; charset=utf-8",
    "/scene.js": "text/javascript; charset=utf-8",
    "/player.js": "text/javascript; charset=utf-8",
    "/vendor/three-replay.min.js": "text/javascript; charset=utf-8",
}
MAX_CONFIG_BYTES = 1024 * 1024
RUN_LOCK = Lock()

FORM_HEAD = """
  <style>
    #simulation-form { background: #fff; border: 1px solid var(--line); border-radius: 12px; margin-bottom: 14px; }
    #simulation-form h2 { padding: 14px 16px 0; }
    .sim-fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 145px), 1fr)); gap: 12px; padding: 12px 16px; }
    .sim-fields label { display: grid; gap: 5px; align-content: start; font-size: 13px; }
    .sim-fields input, .sim-fields select { min-width: 0; width: 100%; }
    .sim-fields input[type="text"] { font: 13px var(--mono); border: 1px solid var(--line); border-radius: 6px; color: inherit; padding: 7px 10px; }
    .sim-fields small { color: var(--muted); }
    #sim-advanced-fields .sim-vector { grid-column: 1 / -1; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px 10px; }
    .sim-vector legend { padding: 0 4px; }
    .sim-vector-rows { display: grid; gap: 8px; }
    .sim-vector-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: end; }
    .sim-vector-row label { flex: 0 1 clamp(76px, 19%, 132px); }
    .sim-vector-row strong { flex: 0 0 76px; padding-bottom: 8px; font-size: 13px; }
    .sim-advanced { margin: 0 16px; }
    .sim-advanced fieldset + fieldset { border-top: 1px solid var(--line); }
    .sim-advanced legend { font-size: 13px; font-weight: 650; }
    .sim-actions { display: flex; gap: 12px; align-items: center; min-width: 0; padding: 12px 16px 14px; }
    #sim-status { font-size: 13px; color: var(--muted); overflow-wrap: anywhere; }
    #sim-status[data-error] { color: #9b3030; }
  </style>
  <script defer src="simulation-controls.js"></script>
"""
FORM_HTML = """
    <form id="simulation-form" aria-labelledby="sim-title" novalidate>
      <h2 id="sim-title">Run a simulation</h2>
      <fieldset id="sim-parameters" disabled>
        <legend class="sr-only">Simulation parameters</legend>
        <div id="sim-quick-fields" class="sim-fields"></div>
        <details class="sim-advanced">
          <summary>Advanced parameters</summary>
          <div id="sim-advanced-fields"></div>
        </details>
      </fieldset>
      <div class="sim-actions">
        <button id="sim-run" type="submit" class="primary" disabled>Run</button>
        <output id="sim-status" role="status">Loading parameters…</output>
      </div>
    </form>
"""
FORM_SCRIPT = """
(() => {
  const form = document.getElementById("simulation-form");
  const parameters = document.getElementById("sim-parameters");
  const quick = document.getElementById("sim-quick-fields");
  const advanced = document.getElementById("sim-advanced-fields");
  const runButton = document.getElementById("sim-run");
  const status = document.getElementById("sim-status");
  const fields = new Map();
  const quickLabels = new Map([
    ["SIM.duration", "Duration (s)"], ["SIM.dt", "Time step (s)"],
    ["payload.mass", "Payload mass (kg)"], ["payload.inertia", "Payload inertia (kg·m²)"],
    ["reference_trajectory.type", "Position trajectory"],
  ]);
  const choices = new Map([
    ["reference_trajectory.type", ["sinusoidal", "circular", "hover", "linear"]],
    ["reference_trajectory.orientation.type", ["sinusoidal", "constant"]],
  ]);
  const pose = ["X (m)", "Z (m)", "Pitch (rad)"];
  const axes = ["X", "Z", "Pitch"];
  const estimateTerms = ["Mass term", "Inertia term"];
  const vectorLayouts = new Map([
    ["SIM.initial_cond", [["Position", pose], ["Velocity", ["X (m/s)", "Z (m/s)", "Pitch (rad/s)"]]]],
    ["controller.Kp", [["", axes]]], ["controller.Kd", [["", axes]]],
    ["reference_trajectory.start", [["", pose]]], ["reference_trajectory.goal", [["", pose]]],
    ["reference_trajectory.circular.center", [["", ["X (m)", "Z (m)"]]]],
    ["adaptation.gamma_w", [["", estimateTerms]]], ["adaptation.w_init", [["", estimateTerms]]],
  ]);
  const uavVectors = new Set([
    "payload.attachment_points", "payload.cable_lengths", "allocation.F_max", "allocation.weights", "allocation.gamma",
  ]);
  const fieldTitles = new Map([
    ["SIM.N", "Number of UAVs"], ["payload.N", "Number of attachment points"],
    ["SIM.initial_cond", "Initial state"], ["payload.attachment_points", "Attachment points in the payload frame"],
    ["payload.cable_lengths", "Cable lengths (m)"], ["allocation.F_max", "Maximum forces (N)"],
    ["allocation.gamma", "Allocator gains (gamma)"], ["adaptation.gamma_w", "Adaptation gains (gamma_w)"],
    ["adaptation.w_init", "Initial parameter estimates (w_init)"],
  ]);
  const groupNames = {
    SIM: "Simulation", payload: "Payload", allocation: "Control allocation", controller: "Controller",
    state_predictor: "State predictor", adaptation: "Adaptation", reference_trajectory: "Reference trajectory",
  };
  const labelFor = (key) => key.replaceAll("_", " ").replace(/^./, (first) => first.toUpperCase());
  const setStatus = (message, error = false) => {
    status.textContent = message;
    status.toggleAttribute("data-error", error);
  };
  let config;

  function uavLayout(field, count) {
    const uavs = Array.from({length: count}, (_, index) => `UAV ${index + 1}`);
    if (field === "payload.attachment_points") return uavs.map((uav) => [uav, ["X (m)", "Z (m)"]]);
    if (field === "allocation.gamma") {
      return [...uavs.map((uav) => [uav, ["Fx", "Fz"]]), ["Multipliers", axes]];
    }
    return [["", uavs]];
  }

  function renderVector(vector, count) {
    const {field, title, cells, root} = vector;
    const layout = vectorLayouts.get(field) ?? uavLayout(field, count);
    const seed = vector.rows ? [] : vector.initial;
    let index = 0;
    root.replaceChildren();
    vector.rows = layout.map(([rowTitle, columns]) => {
      const row = document.createElement("div");
      row.className = "sim-vector-row";
      if (rowTitle) {
        const heading = document.createElement("strong");
        heading.textContent = rowTitle;
        row.append(heading);
      }
      const inputs = columns.map((column, columnIndex) => {
        // Keep the multiplier inputs separate from UAV inputs when the count changes.
        const key = `${rowTitle}/${columnIndex}`;
        if (!cells.has(key)) {
          const label = document.createElement("label");
          label.textContent = column;
          const input = document.createElement("input");
          input.type = "number";
          input.step = "any";
          input.value = seed[index] ?? "";
          input.setAttribute("aria-label", [title, rowTitle, column].filter(Boolean).join(" / "));
          label.append(input);
          cells.set(key, {label, input});
        }
        index += 1;
        const {label, input} = cells.get(key);
        row.append(label);
        return input;
      });
      root.append(row);
      return inputs;
    });
    vector.count = count;
  }

  function addVectorField(group, key, field, title, container) {
    const section = document.createElement("fieldset");
    section.className = "sim-vector";
    const legend = document.createElement("legend");
    legend.textContent = title;
    const root = document.createElement("div");
    root.className = "sim-vector-rows";
    section.append(legend, root);
    container.append(section);
    const vector = {field, title, root, initial: group[key].flat(), cells: new Map()};
    const count = config.SIM.N;
    renderVector(vector, Number.isSafeInteger(count) && count > 0 ? count : 0);
    fields.set(field, {group, key, vector});
  }

  function resizeUavFields() {
    const count = fields.get("SIM.N")?.input.valueAsNumber;
    if (!Number.isSafeInteger(count) || count < 1 || count !== fields.get("payload.N")?.input.valueAsNumber) return;
    for (const field of uavVectors) {
      const vector = fields.get(field)?.vector;
      if (vector && vector.count !== count) renderVector(vector, count);
    }
  }

  function addFields(group, container, path) {
    for (const [key, value] of Object.entries(group)) {
      const keys = [...path, key];
      const field = keys.join(".");
      if (value && typeof value === "object" && !Array.isArray(value)) {
        addFields(value, container, keys);
        continue;
      }
      const title = quickLabels.get(field) ?? fieldTitles.get(field) ?? keys.slice(1).map(labelFor).join(" · ");
      if (Array.isArray(value) && (uavVectors.has(field) || vectorLayouts.has(field))) {
        addVectorField(group, key, field, title, container);
        continue;
      }
      const label = document.createElement("label");
      label.textContent = title;
      const type = typeof value;
      const options = choices.get(field);
      const input = document.createElement(options ? "select" : "input");
      if (options) {
        for (const option of new Set([...options, value])) input.add(new Option(labelFor(option), option));
      } else {
        input.type = type === "number" ? "number" : "text";
        if (type === "number") input.step = "any";
      }
      input.name = field;
      input.value = type === "string" || type === "number" ? value : JSON.stringify(value);
      label.append(input);
      if (field === "SIM.N") {
        const help = document.createElement("small");
        help.id = "sim-uav-count-help";
        help.textContent = "Match the attachment count in Payload to resize the UAV entries.";
        input.setAttribute("aria-label", title);
        input.setAttribute("aria-describedby", help.id);
        label.append(help);
      }
      fields.set(field, {group, key, input, type, title});
      if (!quickLabels.has(field)) container.append(label);
    }
  }

  async function jsonResponse(url, options) {
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `Request failed (HTTP ${response.status}).`);
    return result;
  }

  async function initializeSimulationForm() {
    try {
      config = await jsonResponse("/api/config");
      for (const [key, group] of Object.entries(config)) {
        const section = document.createElement("fieldset");
        const legend = document.createElement("legend");
        const grid = document.createElement("div");
        grid.className = "sim-fields";
        legend.textContent = groupNames[key] ?? labelFor(key);
        addFields(group, grid, [key]);
        if (grid.childElementCount) {
          section.append(legend, grid);
          advanced.append(section);
        }
      }
      for (const field of quickLabels.keys()) {
        if (fields.has(field)) quick.append(fields.get(field).input.parentElement);
      }
      for (const field of ["SIM.N", "payload.N"]) {
        fields.get(field)?.input.addEventListener("input", resizeUavFields);
      }
      parameters.disabled = runButton.disabled = false;
      setStatus("");
    } catch (error) {
      setStatus(`Could not load parameters. ${error.message}`, true);
    }
  }

  function readVector(vector) {
    const rows = vector.rows.map((row) => row.map((input) => {
      if (!Number.isFinite(input.valueAsNumber)) {
        throw new Error(`${input.getAttribute("aria-label")} must be a finite number.`);
      }
      return input.valueAsNumber;
    }));
    return vector.field === "payload.attachment_points" ? rows : rows.flat();
  }

  function readParameters() {
    resizeUavFields();
    for (const {group, key, input, type, title, vector} of fields.values()) {
      if (vector) {
        group[key] = readVector(vector);
      } else if (type === "number") {
        if (!Number.isFinite(input.valueAsNumber)) throw new Error(`${title} must be a finite number.`);
        group[key] = input.valueAsNumber;
      } else if (type === "string") {
        group[key] = input.value;
      } else {
        try {
          group[key] = JSON.parse(input.value);
        } catch {
          throw new Error(`${title} must be valid JSON.`);
        }
      }
    }
    return config;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (runButton.disabled) return;
    parameters.disabled = runButton.disabled = true;
    setStatus("Running simulation…");
    try {
      const {replay, diagnostics} = await jsonResponse("/api/run?diagnostics=1", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(readParameters()),
      });
      ++replayRequest;
      load(replay, "Browser simulation", diagnostics);
      setStatus(`Run complete · ${replay.time.length.toLocaleString()} samples`);
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      parameters.disabled = runButton.disabled = false;
    }
  });

  // Cancel the viewer's initial recorded-replay lookup on the simulation page.
  ++replayRequest;
  showEmpty("Set simulation parameters and click Run.");
  initializeSimulationForm();
})();
"""


def viewer_page():
    template = (VIEWER_DIR / "index.html").read_text(encoding="utf-8")
    if "</head>" not in template or "<main>" not in template:
        raise ValueError("The replay viewer is missing its head or main section.")
    template = template.replace("</head>", FORM_HEAD + "</head>", 1)
    return template.replace("<main>", "<main>" + FORM_HTML, 1).encode("utf-8")


def require_number(value, field, *, positive=False):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    if positive and value <= 0:
        raise ValueError(f"{field} must be positive.")


def require_vector(value, field, size, *, positive=False):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{field} must have {size} entries.")
    for index, entry in enumerate(value):
        require_number(entry, f"{field}[{index}]", positive=positive)


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Submit a simulation configuration as a JSON object.")
    for section in ("payload", "SIM", "allocation", "controller", "state_predictor",
                    "adaptation", "reference_trajectory"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{section} must be a configuration object.")

    sim, payload, allocation = config["SIM"], config["payload"], config["allocation"]
    for section, keys in (
        ("SIM", ("dt", "duration")),
        ("payload", ("mass", "inertia", "width", "height")),
        ("state_predictor", ("nominal_mass", "nominal_inertia")),
        ("adaptation", ("projection_max_norm", "projection_tol")),
    ):
        for key in keys:
            require_number(config[section].get(key), f"{section}.{key}", positive=True)
    if not isfinite(sim["duration"] / sim["dt"]):
        raise ValueError("SIM.duration / SIM.dt must be finite.")

    count = sim.get("N")
    if type(count) is not int or count <= 0:
        raise ValueError("SIM.N must be a positive integer.")
    if type(payload.get("N")) is not int or payload["N"] != count:
        raise ValueError("payload.N must match SIM.N.")
    points = payload.get("attachment_points")
    if not isinstance(points, list) or len(points) != count:
        raise ValueError(f"payload.attachment_points must have {count} entries.")
    for index, point in enumerate(points):
        require_vector(point, f"payload.attachment_points[{index}]", 2)

    require_vector(sim.get("initial_cond"), "SIM.initial_cond", 6)
    require_vector(payload.get("cable_lengths"), "payload.cable_lengths", count)
    require_vector(allocation.get("F_max"), "allocation.F_max", count, positive=True)
    require_vector(allocation.get("weights"), "allocation.weights", count)
    require_vector(allocation.get("gamma"), "allocation.gamma", 2 * count + 3)
    for gain in ("Kp", "Kd"):
        require_vector(config["controller"].get(gain), f"controller.{gain}", 3)
    adaptation = config["adaptation"]
    require_vector(adaptation.get("gamma_w"), "adaptation.gamma_w", 2)
    if "w_init" in adaptation:
        require_vector(adaptation["w_init"], "adaptation.w_init", 2)


class SimulationRequestHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json_bytes(self, status, body):
        self.send_bytes(status, body, "application/json; charset=utf-8")

    def send_json_error(self, status, message):
        self.send_json_bytes(status, json.dumps({"error": message}).encode("utf-8"))

    def do_GET(self):
        if self.path == "/simulation-controls.js":
            self.send_bytes(HTTPStatus.OK, FORM_SCRIPT.encode("utf-8"), "text/javascript; charset=utf-8")
            return
        if self.path == "/" or self.path in VIEWER_ASSETS:
            try:
                if self.path == "/":
                    body, content_type = viewer_page(), "text/html; charset=utf-8"
                else:
                    body = (VIEWER_DIR / self.path[1:]).read_bytes()
                    content_type = VIEWER_ASSETS[self.path]
            except (OSError, ValueError) as exc:
                self.send_json_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Could not load the replay viewer: {exc}")
                return
            self.send_bytes(HTTPStatus.OK, body, content_type)
            return
        if self.path != "/api/config":
            self.send_json_error(HTTPStatus.NOT_FOUND, "Unknown endpoint.")
            return

        try:
            config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
            body = json.dumps(config, allow_nan=False).encode("utf-8")
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            self.send_json_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Could not load config.yaml: {exc}")
            return
        self.send_json_bytes(HTTPStatus.OK, body)

    def do_POST(self):
        include_diagnostics = self.path == "/api/run?diagnostics=1"
        if self.path != "/api/run" and not include_diagnostics:
            self.send_json_error(HTTPStatus.NOT_FOUND, "Unknown endpoint.")
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Submit the configuration as application/json.")
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
            if length <= 0:
                raise ValueError
        except ValueError:
            self.send_json_error(HTTPStatus.BAD_REQUEST, "A configuration request body is required.")
            return
        if length > MAX_CONFIG_BYTES:
            self.send_json_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The configuration request is too large.")
            return

        try:
            config = json.loads(self.rfile.read(length))
            validate_config(config)
        except (ValueError, OverflowError, RecursionError) as exc:
            self.send_json_error(HTTPStatus.BAD_REQUEST, f"Invalid configuration: {exc}")
            return

        if not RUN_LOCK.acquire(blocking=False):
            self.send_json_error(HTTPStatus.CONFLICT, "A simulation is already running.")
            return
        try:
            with TemporaryDirectory(prefix="payload-run-") as directory:
                replay_path = Path(directory) / "replay.json"
                diagnostics = {}
                run_simulation(
                    config, replay_path=replay_path,
                    diagnostics_callback=diagnostics.update if include_diagnostics else None,
                )
                body = replay_path.read_bytes()
            if include_diagnostics:
                body = json.dumps(
                    {"replay": json.loads(body), "diagnostics": diagnostics},
                    allow_nan=False, separators=(",", ":"),
                ).encode("utf-8")
        except (KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            self.send_json_error(HTTPStatus.UNPROCESSABLE_ENTITY, f"Simulation failed: {exc}")
            return
        except OSError as exc:
            self.send_json_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Could not read or write replay: {exc}")
            return
        finally:
            RUN_LOCK.release()
        self.send_json_bytes(HTTPStatus.OK, body)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local HTTP port (default: 8000).")
    args = parser.parse_args()

    with ThreadingHTTPServer(("127.0.0.1", args.port), SimulationRequestHandler) as server:
        print(f"Open the simulation tool at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
