// Station dashboard. Talks to deploy.station.server:
//   GET /api/config, POST /api/command, WS /ws (JSON snapshot/tick + binary JPEG: 1 byte channel, then the image)
//   Channels ("<camera>.color" / "<camera>.depth") come from config.camera.channels; the byte is the index.
import { TimeChart, cssColor, fmt } from "./chart.js";
import { SkeletonView, boxLines, chainFrames, chainLinkFrames, dist, gridLines, mul, pos, prepareChain, zAxis } from "./skeleton.js";
import { MeshView, loadRobotMeshes } from "./mesh3d.js";

const $ = (id) => document.getElementById(id);
const DEG = 180 / Math.PI;
let CHANNELS = [];   // byte 0 of a binary message -> channel (server CHANNELS, from /api/config camera.channels)
const camId = (ch) => `cam-${ch.replace(".", "-")}`;   // "oak_1.depth" -> "cam-oak_1-depth" (index.html ids)
// name -> [title, unit, smallest y range shown (keeps noise from filling the plot)]
const METRIC_NAMES = {
  latency_ms: ["Policy latency", "ms", 10],
  loop_hz: ["Loop rate", "Hz", 4],
  "obs_age_ms.hand": ["Hand obs. age", "ms", 20],
  "obs_age_ms.arm": ["Arm obs. age", "ms", 20],
  "obs_age_ms.objects": ["Object points age", "ms", 20],
  hand_clip_deg: ["Hand clipped", "deg", 2],
  arm_clip_mm: ["Arm clipped", "mm", 2],
};
const METRIC_ORDER = Object.keys(METRIC_NAMES);

const state = {
  config: null,
  series: new Map(),         // name -> {t: [], v: [[...]]}
  meta: {},
  policy: {},
  health: {},
  clockOffset: 0,            // server time - browser time (s)
  lastTick: 0,               // browser time of the last tick (ms)
  connected: false,
  windowS: 30,
  paused: false,
  pausedAt: null,
  cam: { view: "color", which: "both", frames: {}, urls: {} },
  charts: { metrics: new Map() },
  events: [],
  robot: null,               // skeleton views, chains and derived-series cursors (buildRobot)
};

const serverNow = () => Date.now() / 1000 + state.clockOffset;

// --- series store ---------------------------------------------------------------------------
function addSeries(batch) {
  const keep = state.config ? state.config.history_s : 60;
  for (const [name, { t, v }] of Object.entries(batch)) {
    let s = state.series.get(name);
    if (!s) { s = { t: [], v: [] }; state.series.set(name, s); }
    for (let i = 0; i < t.length; i++) { s.t.push(t[i]); s.v.push(v[i]); }
    const cutoff = t[t.length - 1] - keep;
    let drop = 0;
    while (drop < s.t.length && s.t[drop] < cutoff) drop++;
    if (drop > 0) { s.t.splice(0, drop); s.v.splice(0, drop); }
  }
}
const series = (name) => state.series.get(name);

function latest(name) {
  const s = series(name);
  if (!s || !s.t.length) return null;
  return { t: s.t[s.t.length - 1], v: s.v[s.v.length - 1] };
}

// --- commands -------------------------------------------------------------------------------
async function send(target, cmd) {
  const out = $("cmd-result");
  try {
    const res = await fetch("/api/command", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ target, cmd }),
    });
    const body = await res.json().catch(() => ({ ok: false, message: `HTTP ${res.status}` }));
    out.dataset.ok = String(!!body.ok);
    out.textContent = `${target} ${cmd}: ${body.message}`;
    return body;
  } catch (e) {
    out.dataset.ok = "false";
    out.textContent = `${target} ${cmd}: station unreachable (${e.message})`;
    return { ok: false };
  }
}

function estop() {
  send("all", "estop");
}

function setupControls() {
  $("estop").addEventListener("click", estop);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !e.repeat) { e.preventDefault(); estop(); }
  });
  document.querySelectorAll("[data-tracker]").forEach((btn) => {
    btn.addEventListener("click", () => send("tracker", btn.dataset.tracker));
  });
  document.querySelectorAll("[data-policy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cmd = btn.dataset.policy;
      if (cmd === "start" && !confirm("Start the policy?\n\nIts actions are sent to the hand and arm: the robot moves.")) return;
      if (cmd === "home" && !confirm("Move the arm and hand to home? The robot will move.")) return;
      send("policy", cmd);
    });
  });
  document.querySelectorAll("[data-hand]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cmd = btn.dataset.hand;
      if (cmd === "estop" && !confirm("Hand E-stop releases torque and disconnects the hand. hand_node must be restarted to use it again. Continue?")) return;
      send("hand", cmd);
    });
  });
  document.querySelectorAll("[data-cam-which]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cam.which = btn.dataset.camWhich;
      document.querySelector(".cams").dataset.which = state.cam.which;
      document.querySelectorAll("[data-cam-which]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      try { localStorage.setItem("cam-which", state.cam.which); } catch { /* storage unavailable */ }
    });
  });
  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cam.view = btn.dataset.cam;
      document.querySelector(".cams").dataset.view = state.cam.view;
      document.querySelectorAll("[data-cam]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      try { localStorage.setItem("cam-view", state.cam.view); } catch { /* storage unavailable */ }
    });
  });
  document.querySelectorAll("[data-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.windowS = Number(btn.dataset.window);
      document.querySelectorAll("[data-window]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    });
  });
  $("pause").addEventListener("click", () => {
    state.paused = !state.paused;
    state.pausedAt = state.paused ? serverNow() : null;
    $("pause").setAttribute("aria-pressed", String(state.paused));
    $("pause").textContent = state.paused ? "Resume" : "Pause";
  });
  $("events-clear").addEventListener("click", () => { state.events = []; renderEvents(); });
  try {
    const v = localStorage.getItem("cam-view");
    if (v) document.querySelector(`[data-cam="${v}"]`)?.click();
    const w = localStorage.getItem("cam-which");
    if (w) document.querySelector(`[data-cam-which="${w}"]`)?.click();
  } catch { /* storage unavailable */ }
}

// --- policy panel ---------------------------------------------------------------------------
const POLICY_TONE = { idle: "muted", preview: "good", running: "warning", homing: "warning", fault: "critical" };

function renderTracker() {
  const t = state.tracker || {};
  const st = $("t-status");
  st.replaceChildren();
  const badge = document.createElement("span");
  badge.className = "status";
  badge.dataset.s = t.status === "tracking" ? "running" : t.status === "lost" ? "fault" : t.status === "initializing" ? "homing" : "idle";
  badge.textContent = t.status || "no tracker_node";
  st.appendChild(badge);
  const msg = $("t-message");
  msg.hidden = !t.message;
  msg.textContent = t.message || "";
  msg.dataset.level = t.status === "lost" || (t.message || "").includes("failed") ? "warn" : "info";
  document.querySelectorAll("[data-tracker]").forEach((b) => {
    b.disabled = !state.connected || !t.status || (b.dataset.tracker === "init" && t.status === "initializing");
  });
}

function renderPolicy() {
  const p = state.policy || {};
  const known = !!p.status && state.connected;
  const status = p.status || "unknown";
  const pill = $("policy-pill");
  pill.dataset.tone = known ? POLICY_TONE[status] || "muted" : "muted";
  pill.querySelector(".label").textContent = p.status ? `Policy: ${status}` : "Policy: no state yet";
  $("live-banner").hidden = status !== "running";

  const st = $("p-status");
  st.replaceChildren();
  const badge = document.createElement("span");
  badge.className = "status";
  badge.dataset.s = status;
  badge.textContent = status === "preview" ? "preview (robot does not move)" : status;
  st.appendChild(badge);
  $("p-steps").textContent = p.steps ?? "–";
  $("p-plugin").textContent = p.plugin || state.config?.policy.plugin || "–";
  $("p-ckpt").textContent = state.config?.policy.checkpoint || "none";
  $("p-home").textContent = p.home_configured === undefined ? "–" : p.home_configured ? "configured" : "not set (hand only)";

  const msg = $("p-message");
  msg.hidden = !p.message;
  msg.textContent = p.message || "";
  const refused = !!p.message && p.message.includes(": ") && !p.message.endsWith(": ok") && !p.message.startsWith("home:");
  msg.dataset.level = status === "fault" ? "error" : refused ? "warn" : "info";

  const idle = status === "idle" || status === "fault";   // policy_node starts from idle or fault only (stop a preview first)
  const active = status === "running" || status === "homing" || status === "preview";
  const enable = { preview: idle, start: idle, home: idle, stop: active, reset: known };
  document.querySelectorAll("[data-policy]").forEach((b) => {
    const cmd = b.dataset.policy;
    b.disabled = !known || !enable[cmd];
    if (cmd === "preview" || cmd === "start") b.setAttribute("aria-pressed", String(status === (cmd === "start" ? "running" : cmd)));
  });
  document.querySelectorAll("[data-hand]").forEach((b) => { b.disabled = !state.connected; });
}

// --- connection -----------------------------------------------------------------------------
function renderConn() {
  const el = $("conn");
  const stalled = state.connected && Date.now() - state.lastTick > 1500;
  el.dataset.tone = !state.connected ? "critical" : stalled ? "warning" : "good";
  el.querySelector(".label").textContent = !state.connected ? "Disconnected, retrying…" : stalled ? "Connected, no updates" : "Connected";
  document.body.classList.toggle("offline", !state.connected);
}

// --- health ---------------------------------------------------------------------------------
function renderHealth() {
  const body = $("health-body");
  const expected = state.config ? Object.keys(state.config.expected_hz) : [];
  const topics = Object.keys(state.health).sort((a, b) => {
    const ia = expected.indexOf(a), ib = expected.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
  const rows = topics.map((topic) => {
    const h = state.health[topic];
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    topic.split(/(?<=\/)/).forEach((part, i) => {  // allow line breaks only after a slash
      if (i) name.appendChild(document.createElement("wbr"));
      name.appendChild(document.createTextNode(part));
    });
    // command topics have no expected rate: silence is normal while nothing is commanding
    const status = !h.expected_hz && h.status === "missing" ? "quiet" : h.status;
    const st = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "status";
    badge.dataset.s = status === "quiet" ? "idle" : status;
    badge.textContent = status;
    st.appendChild(badge);
    const rate = document.createElement("td");
    rate.className = "r num";
    rate.textContent = h.hz === null ? "–" : h.expected_hz ? `${fmt(h.hz, 1)} / ${h.expected_hz} Hz` : `${fmt(h.hz, 1)} Hz`;
    const age = document.createElement("td");
    age.className = "r num";
    age.textContent = h.age_s === null ? "–" : h.age_s < 10 ? `${h.age_s.toFixed(2)} s` : `${Math.round(h.age_s)} s`;
    tr.title = h.expected_hz ? "Expected rate from station.yaml" : "Command topic: quiet while idle is normal";
    tr.append(name, st, rate, age);
    return tr;
  });
  body.replaceChildren(...rows);
}

// --- charts ---------------------------------------------------------------------------------
function syncMetricCharts() {
  const names = Object.keys(state.meta).filter((k) => k.startsWith("metric.")).map((k) => k.slice(7));
  names.sort((a, b) => {
    const ia = METRIC_ORDER.indexOf(a), ib = METRIC_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
  });
  const box = $("metrics");
  for (const name of names) {
    if (state.charts.metrics.has(name)) continue;
    const [title, unit, minSpan] = METRIC_NAMES[name] ||
      (name.startsWith("obs_age_ms.") ? [`${state.config.camera.labels[name.slice(11)] || name.slice(11)} camera obs. age`, "ms", 20] :
       [name.startsWith("policy.") ? `policy: ${name.slice(7)}` : name, "", 1]);
    const el = document.createElement("div");
    el.className = "chart";
    const chart = new TimeChart(el, {
      title, unit, digits: 1, minSpan,
      series: [{ label: title, color: "var(--s1)", get: () => series(`metric.${name}`) }],
    });
    state.charts.metrics.set(name, { chart, el });
  }
  // keep DOM order stable and sorted
  const els = names.map((n) => state.charts.metrics.get(n).el);
  if (els.some((el, i) => box.children[i] !== el)) box.replaceChildren(...els);
  $("metrics-empty").hidden = names.length > 0;
}

function drawCharts() {
  const now = state.paused ? state.pausedAt : serverNow();
  const w = state.windowS;
  state.charts.metrics.forEach(({ chart }) => chart.draw(now, w));
}


// --- robot skeletons ------------------------------------------------------------------------
const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const TRAIL_S = 3;          // end-effector trails
const LAG_SEARCH_S = 3;     // how far back the lag estimate looks for the command matching the arm's position
const PREVIEW_MAX_AGE_S = 1;

// last sample at or before t (binary search), or null
function sampleAt(s, t) {
  if (!s || !s.t.length) return null;
  let lo = 0, hi = s.t.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (s.t[mid] <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans < 0 ? null : { t: s.t[ans], v: s.v[ans] };
}

function trail(name, sinceT) {
  const s = series(name);
  if (!s) return [];
  const out = [];
  for (let i = s.t.length - 1; i >= 0 && s.t[i] >= sinceT; i--) if (s.v[i][0] !== null) out.push(s.v[i]);
  return out.reverse();
}

const finite = (v) => v && v.every((x) => x !== null && Number.isFinite(x));

function armFrames(q) {
  return q ? chainFrames(state.robot.armChain, q) : null;
}

// fingertip positions (5 x [x,y,z]) and the polyline of each finger, palm frame; null if q is incomplete
function handPose(q) {
  if (!q) return null;
  const fingers = {};
  for (const f of FINGERS) {
    const frames = chainFrames(state.robot.fingers[f], q);
    if (!frames) return null;
    fingers[f] = frames.slice(0, -1).map(pos);   // joint locations, ending at the fixed fingertip frame
  }
  return { fingers, tips: FINGERS.map((f) => fingers[f][fingers[f].length - 1]) };
}

function pushDerived(name, t, v) {
  let s = state.series.get(name);
  if (!s) { s = { t: [], v: [] }; state.series.set(name, s); }
  s.t.push(t); s.v.push([v]);
  const keep = state.config ? state.config.history_s : 60;
  let drop = 0;
  while (drop < s.t.length && s.t[drop] < t - keep) drop++;
  if (drop) { s.t.splice(0, drop); s.v.splice(0, drop); }
}

// tracking errors as series, sampled at each measurement against the command in force at that moment
function updateDerived() {
  const r = state.robot;
  if (!r) return;
  const meas = series("arm.pos"), cmd = series("arm.cmd");
  if (meas && cmd) {
    for (let i = 0; i < meas.t.length; i++) {
      if (meas.t[i] <= r.cursor.arm) continue;
      const c = sampleAt(cmd, meas.t[i]);
      if (c && finite(c.v) && finite(meas.v[i])) pushDerived("derived.arm_err", meas.t[i], dist(c.v, meas.v[i]));
      r.cursor.arm = meas.t[i];
    }
  }
  const hq = series("hand.q"), hc = series("hand.cmd");
  if (hq && hc) {
    let lastCmd = null, lastPose = null;
    for (let i = 0; i < hq.t.length; i++) {
      if (hq.t[i] <= r.cursor.hand) continue;
      r.cursor.hand = hq.t[i];
      const c = sampleAt(hc, hq.t[i]);
      if (!c) continue;
      if (!lastCmd || c.t !== lastCmd.t) { lastCmd = c; lastPose = handPose(c.v); }   // FK once per command
      const a = handPose(hq.v[i]);
      if (!a || !lastPose) continue;
      pushDerived("derived.hand_err", hq.t[i], a.tips.reduce((sum, p, k) => sum + dist(p, lastPose.tips[k]), 0) / 5);
    }
  }
}

function resetDerived() {
  if (!state.robot) return;
  state.robot.cursor = { arm: -Infinity, hand: -Infinity };
  state.series.delete("derived.arm_err");
  state.series.delete("derived.hand_err");
}

// how long ago the command was where the arm is now; null if not moving or no match
function armLag(measured, tNow) {
  const cmd = series("arm.cmd");
  if (!cmd || !measured) return null;
  let best = null, bestD = Infinity, moved = 0, prev = null;
  for (let i = cmd.t.length - 1; i >= 0 && cmd.t[i] >= tNow - LAG_SEARCH_S; i--) {
    const v = cmd.v[i];
    if (!finite(v)) continue;
    if (prev) moved += dist(prev, v);
    prev = v;
    const d = dist(v, measured);
    if (d < bestD) { bestD = d; best = cmd.t[i]; }
  }
  if (best === null || moved < 0.003) return null;             // commands not moving: nothing to lag behind
  if (bestD > 0.003) return { behind: true };                     // further behind than the search window or off-path
  return { s: Math.max(0, tNow - best) };
}

function buildRobot() {
  const k = state.config.kinematics;
  if (!k) return;
  const fingers = Object.fromEntries(FINGERS.map((f) => [f, prepareChain(k.hand.fingers[f])]));
  state.robot = { armChain: prepareChain(k.arm.chain), fingers, cursor: { arm: -Infinity, hand: -Infinity },
                  flangeTower: k.arm.T_flange_tower ? k.arm.T_flange_tower.flat() : null,
                  wristChain: k.arm.wrist ? prepareChain(k.arm.wrist) : null };

  // hand bounds: open (zero), neutral, closed (upper limits) and halfway poses, plus a margin. Not the lower
  // limits: they bend every finger backwards at once, which would leave the usual poses small in the view.
  const lo = state.config.joint_lower, hi = state.config.joint_upper;
  const pts = [];
  for (const q of [hi, state.config.hand_neutral, lo.map((x, i) => (x + hi[i]) / 2), lo.map(() => 0)]) {
    const p = handPose(q);
    if (p) for (const f of FINGERS) pts.push(...p.fingers[f]);
  }
  pts.push([0, 0, 0]);
  const hb = [0, 1, 2].map((a) => {
    const v = pts.map((p) => p[a]);
    const mn = Math.min(...v), mx = Math.max(...v), m = (mx - mn) * 0.08 + 0.005;
    return [mn - m, mx + m];
  });
  state.robot.hand = new SkeletonView($("hand-view"), { bounds: hb, yaw: Math.PI + 0.3, pitch: 0.15 });

  const ws = state.config.arm.workspace;
  const ab = [[Math.min(-0.1, ws.x[0]), Math.max(0.75, ws.x[1])], [Math.min(-0.4, ws.y[0]), Math.max(0.4, ws.y[1])],
              [0, Math.max(0.85, ws.z[1])]];
  state.robot.armBounds = ab;
  // default: the operator's view, behind the base looking along +x (screen right = robot right), a little from the right
  state.robot.arm = new SkeletonView($("arm-view"), { bounds: ab, yaw: -1.2, pitch: 0.35 });
  // real robot meshes (WebGL, mesh3d.js) under the 2D overlay, once loaded; the line skeleton until then or if
  // WebGL / the mesh files (packages/deploy/assets/robot) are missing
  if (state.config.robot_assets) {
    loadRobotMeshes().then((d) => {
      if (!d) return;
      try {
        state.robot.meshes = MeshView.create($("arm-view"), d.manifest, d.bin);
        state.robot.arm.dirty = true;
      } catch (e) {
        console.warn("robot meshes unavailable, keeping the line skeleton:", e);
      }
    });
  }
  state.robot.grid = gridLines([-0.2, ab[0][1]], ab[1], 0.1);
  state.robot.workspace = boxLines(ws);

  state.robot.armChart = new TimeChart($("arm-err-chart"), {
    title: "Cmd − measured", unit: "mm", digits: 1, minSpan: 5,
    series: [{ label: "cmd − measured", color: "var(--s2)", scale: 1000, get: () => series("derived.arm_err") }],
  });
  state.robot.handChart = new TimeChart($("hand-err-chart"), {
    title: "Fingertip error (mean)", unit: "mm", digits: 1, minSpan: 5,
    series: [{ label: "fingertip error", color: "var(--s2)", scale: 1000, get: () => series("derived.hand_err") }],
  });
}

const ageText = (t) => {
  if (t === null || t === undefined) return "never";
  const a = serverNow() - t;
  return a < 1 ? `${Math.round(a * 1000)} ms ago` : a < 120 ? `${a.toFixed(1)} s ago` : `${Math.round(a / 60)} min ago`;
};
const lastT = (name) => latest(name)?.t ?? null;

function drawArm() {
  const r = state.robot;
  const q = latest("arm.q"), m = latest("arm.pos"), c = latest("arm.cmd"), p = latest("policy.arm");
  const now = serverNow();
  const previewOn = ["preview", "running"].includes(state.policy.status) && p && now - p.t < PREVIEW_MAX_AGE_S;
  const key = [q?.t, m?.t, c?.t, previewOn && p.t, r.flangeTower && latest("hand.q")?.t, !!r.meshes, state.connected,
               Math.floor(now)].join();
  if (!r.arm.needs(key)) return;

  const lines = [
    ...r.grid.map((pts) => ({ pts, color: "var(--grid)", width: 1 })),
    ...r.workspace.map((pts) => ({ pts, color: "var(--axis)", width: 1, dash: [4, 4] })),
  ];
  const dots = [{ p: [0, 0, 0], color: "var(--muted)", r: 4, label: "base", labelColor: "var(--muted)" }];
  const frames = armFrames(q && q.v);
  const models = [];   // robot meshes (mesh3d.js), when loaded: [{mesh, T}]
  let ee = null;
  if (frames) {
    const T = frames[frames.length - 1];
    ee = pos(T);
    if (r.meshes) {
      const links = chainLinkFrames(r.armChain, q.v);
      for (const [name, Tl] of Object.entries(links || {})) models.push({ mesh: name, T: Tl });
    } else {
      const pts = [];
      for (const F of frames) {
        const pt = pos(F);
        if (!pts.length || dist(pts[pts.length - 1], pt) > 1e-6) pts.push(pt);
      }
      lines.push({ pts, color: "var(--s1)", width: 5, alpha: 0.85 });
      for (const pt of pts.slice(1, -1)) dots.push({ p: pt, color: "var(--surface)", r: 2.5 });
    }
    const hq = latest("hand.q");
    const hv = hq ? hq.v : state.config.hand_neutral;
    const wristLinks = r.flangeTower ? chainLinkFrames(r.wristChain, hv) : null;
    const pose = wristLinks ? handPose(hv) : null;
    if (pose) {
      // the ORCA at the flange (arm.T_flange_mount): tower fixed to the flange, palm at the live wrist angle;
      // equals kinematics.hand_points.flange_to_palm(mount, wrist)
      const Tt = mul(T, r.flangeTower);
      const Tp = mul(Tt, wristLinks.palm);
      const at = (p) => [Tp[0] * p[0] + Tp[1] * p[1] + Tp[2] * p[2] + Tp[3],
                         Tp[4] * p[0] + Tp[5] * p[1] + Tp[6] * p[2] + Tp[7],
                         Tp[8] * p[0] + Tp[9] * p[1] + Tp[10] * p[2] + Tp[11]];
      const f = pose.fingers;
      if (r.meshes) {
        models.push({ mesh: "tower", T: Tt });   // forearm + tower, fixed to the flange
        models.push({ mesh: "palm", T: Tp });
        for (const name of FINGERS) {
          const links = chainLinkFrames(r.fingers[name], hv);
          for (const [link, Tl] of Object.entries(links || {})) models.push({ mesh: link, T: mul(Tp, Tl) });
        }
      } else {
        lines.push({ pts: [ee, at([0, 0, 0])], color: "var(--s1)", width: 3, alpha: 0.6 });   // plate + forearm
        lines.push({ pts: [[0, 0, 0], f.thumb[0], f.index[0], f.middle[0], f.ring[0], f.pinky[0], [0, 0, 0]].map(at),
                     color: "var(--s1)", width: 1.5, alpha: 0.8 });
        for (const name of FINGERS) lines.push({ pts: f[name].map(at), color: "var(--s1)", width: 2, alpha: 0.9 });
      }
      // palm normal: which way the palm faces
      const pc = at([0, 0, 0.07]), pn = at([0, 0.12, 0.07]);
      lines.push({ pts: [pc, pn], color: "var(--s3)", width: 2.5 });
      dots.push({ p: pn, color: "var(--s3)", r: 3.5 });
    } else if (!r.meshes) {
      const z = zAxis(T);
      lines.push({ pts: [ee, [ee[0] + 0.06 * z[0], ee[1] + 0.06 * z[1], ee[2] + 0.06 * z[2]]], color: "var(--s1)", width: 2 });
    }
  } else if (m && finite(m.v)) {
    ee = m.v;   // no joint angles: the end effector alone
  }
  lines.push({ pts: trail("arm.pos", now - TRAIL_S), color: "var(--s1)", width: 1.5, alpha: 0.6 });
  if (c && finite(c.v)) {
    lines.push({ pts: trail("arm.cmd", now - TRAIL_S), color: "var(--s2)", width: 1.5, alpha: 0.7, dash: [3, 3] });
    if (ee) lines.push({ pts: [ee, c.v], color: "var(--s2)", width: 1.5, dash: [2, 3] });
  }
  if (ee) dots.push({ p: ee, color: "var(--s1)", r: 5, label: frames ? "end effector" : "end effector (no joint data)", labelDy: 10 });
  if (c && finite(c.v)) dots.push({ p: c.v, color: "var(--s2)", r: 6, ring: true, label: "commanded", labelDy: -10 });
  if (previewOn && finite(p.v)) dots.push({ p: p.v, color: "var(--s3)", r: 6, ring: true, label: "policy", labelDy: -10 });
  r.arm.draw({ lines, dots }, key);
  if (r.meshes) r.meshes.render(r.arm, models);   // same camera: the view has just fitted itself

  // readouts
  const measured = m && finite(m.v) ? m.v : ee;
  $("arm-err").textContent = c && finite(c.v) && measured ? `${(dist(c.v, measured) * 1000).toFixed(1)} mm` : "–";
  const lag = c && measured ? armLag(measured, m ? m.t : now) : null;
  $("arm-lag").textContent = !c ? "–" : !lag ? "settled" : lag.behind ? "> 3 s / off path" : `${Math.round(lag.s * 1000)} ms`;
  $("arm-cmd-age").textContent = ageText(c?.t);
  $("arm-hint").textContent = !q && !m ? "No arm data: is the arm controller running?"
    : !q ? `No joint angles on ${state.config.kinematics.arm.topic}: showing the end effector only.`
    : !c ? "No commands yet: they are sent while a policy runs (Start). Drag to rotate, double-click to reset."
    : "Drag to rotate, double-click to reset.";
}

function drawHand() {
  const r = state.robot;
  const a = latest("hand.q"), c = latest("hand.cmd"), p = latest("policy.hand");
  const now = serverNow();
  const previewOn = ["preview", "running"].includes(state.policy.status) && p && now - p.t < PREVIEW_MAX_AGE_S;
  const key = [a?.t, c?.t, previewOn && p.t, state.connected, Math.floor(now)].join();
  if (!r.hand.needs(key)) return;

  const lines = [], dots = [];
  const add = (pose, color, width, alpha, dash, tipLabels) => {
    if (!pose) return;
    const f = pose.fingers;
    const palm = [[0, 0, 0], f.thumb[0], f.index[0], f.middle[0], f.ring[0], f.pinky[0], [0, 0, 0]];
    lines.push({ pts: palm, color, width: Math.max(1, width - 1.5), alpha: alpha * 0.7, dash });
    for (const name of FINGERS) {
      lines.push({ pts: f[name], color, width, alpha, dash });
      const tip = f[name][f[name].length - 1];
      dots.push({ p: tip, color, r: width > 2.5 ? 3.5 : 2.5, label: tipLabels && name === "thumb" ? "thumb" : "",
                  labelColor: "var(--muted)" });
    }
  };
  const cmdPose = c ? handPose(c.v) : null, achieved = a ? handPose(a.v) : null;
  add(previewOn ? handPose(p.v) : null, "var(--s3)", 2, 0.9, [4, 3], false);
  add(cmdPose, "var(--s2)", 2, 0.9, [], false);
  add(achieved, "var(--s1)", 3.5, 1, [], true);
  r.hand.draw({ lines, dots }, key);

  if (achieved && cmdPose) {
    const d = achieved.tips.map((t, k) => dist(t, cmdPose.tips[k]));
    $("hand-err").textContent = `${(d.reduce((x, y) => x + y, 0) / 5 * 1000).toFixed(1)} mm (max ${(Math.max(...d) * 1000).toFixed(1)})`;
    let worst = -1, worstErr = 0;
    a.v.forEach((x, i) => {
      const y = c.v[i];
      if (x !== null && y !== null && Math.abs(x - y) > worstErr) { worstErr = Math.abs(x - y); worst = i; }
    });
    $("hand-jerr").textContent = worst < 0 ? "–" : `${(worstErr * DEG).toFixed(1)}° ${state.config.joint_names[worst]}`;
  } else {
    $("hand-err").textContent = "–";
    $("hand-jerr").textContent = "–";
  }
  $("hand-cmd-age").textContent = ageText(c?.t);
}

function drawRobot() {
  if (!state.robot) return;
  drawArm();
  drawHand();
  const now = state.paused ? state.pausedAt : serverNow();
  state.robot.armChart.draw(now, 10);
  state.robot.handChart.draw(now, 10);
}

// --- camera ---------------------------------------------------------------------------------
function onFrame(buf) {
  const bytes = new Uint8Array(buf);
  const ch = CHANNELS[bytes[0]];
  if (!ch) return;
  const blob = new Blob([bytes.subarray(1)], { type: "image/jpeg" });
  const url = URL.createObjectURL(blob);
  const img = $(camId(ch));
  const old = state.cam.urls[ch];
  img.onload = () => { if (old) URL.revokeObjectURL(old); };
  img.src = url;
  state.cam.urls[ch] = url;
  const f = state.cam.frames[ch];
  f.push(performance.now());
  while (f.length && f[0] < performance.now() - 2000) f.shift();
}

function renderCameraRates() {
  for (const ch of CHANNELS) {
    const f = state.cam.frames[ch];
    while (f.length && f[0] < performance.now() - 2000) f.shift();
    const el = $(`${camId(ch)}-rate`);
    if (!state.cam.urls[ch]) el.textContent = "no frames";
    else if (!f.length) el.textContent = "stale (no frame for 2 s)";
    else el.textContent = `${(f.length / 2).toFixed(0)} fps shown`;
  }
}

// --- events ---------------------------------------------------------------------------------
function renderEvents() {
  const list = $("events");
  const items = state.events.slice(-300).reverse().map((e) => {
    const li = document.createElement("li");
    li.dataset.level = e.level;
    const time = document.createElement("span");
    time.className = "time";
    time.textContent = new Date((e.t - state.clockOffset) * 1000).toLocaleTimeString([], { hour12: false });
    const lvl = document.createElement("span");
    lvl.className = "lvl";
    lvl.dataset.level = e.level;
    lvl.textContent = e.level;
    const src = document.createElement("span");
    src.className = "src";
    src.textContent = e.source;
    const msg = document.createElement("span");
    msg.className = "msg";
    msg.textContent = e.text;
    li.append(time, lvl, src, msg);
    return li;
  });
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No events.";
    items.push(li);
  }
  list.replaceChildren(...items);
}

// --- websocket ------------------------------------------------------------------------------
let retryMs = 500;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { retryMs = 500; };
  ws.onmessage = (msg) => {
    if (typeof msg.data !== "string") { onFrame(msg.data); return; }
    const m = JSON.parse(msg.data);
    if (m.type === "snapshot") {
      state.series.clear();
      state.meta = m.series_meta;
      addSeries(m.series);
      resetDerived();
      updateDerived();
      state.connected = true;
      state.lastTick = Date.now();
      syncMetricCharts();
      return;
    }
    if (m.type !== "tick") return;
    state.clockOffset = m.now - Date.now() / 1000;
    state.lastTick = Date.now();
    state.connected = true;
    state.meta = m.series_meta;
    addSeries(m.series);
    updateDerived();
    state.health = m.health;
    state.policy = m.policy || {};
    state.tracker = m.tracker || {};
    if (m.events.length) {
      state.events.push(...m.events);
      if (state.events.length > 500) state.events.splice(0, state.events.length - 500);
      renderEvents();
    }
    syncMetricCharts();
  };
  ws.onclose = () => {
    state.connected = false;
    renderConn();
    renderPolicy();
    setTimeout(connect, retryMs);
    retryMs = Math.min(retryMs * 2, 5000);
  };
  ws.onerror = () => ws.close();
}

// --- main loop ------------------------------------------------------------------------------
let lastDom = 0;
function frame(ts) {
  if (state.config) {
    if (ts - lastDom > 66) {  // ~15 Hz for DOM-heavy panels
      lastDom = ts;
      renderConn();
      renderPolicy();
      renderTracker();
      renderHealth();
      renderCameraRates();
    }
    drawCharts();
    drawRobot();
  }
  requestAnimationFrame(frame);
}

async function main() {
  setupControls();
  renderEvents();
  for (;;) {
    try {
      const res = await fetch("/api/config");
      state.config = await res.json();
      break;
    } catch {
      renderConn();
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  const c = state.config;
  $("policy-name").textContent = `${c.policy.plugin} @ ${c.policy.hz} Hz`;
  const [near, far] = c.camera.depth_range_mm;
  document.querySelectorAll(".depth-near").forEach((el) => { el.textContent = `${(near / 1000).toFixed(2)} m`; });
  document.querySelectorAll(".depth-far").forEach((el) => { el.textContent = `${(far / 1000).toFixed(1)} m`; });
  // camera channels and names from /api/config (station.yaml cameras.use + cameras.label)
  CHANNELS = c.camera.channels;
  for (const ch of CHANNELS) state.cam.frames[ch] = [];
  // cameras not in use (station.yaml cameras.use) lose their tiles; one camera needs no camera picker
  document.querySelectorAll("figure[data-src], [data-cam-which]").forEach((el) => {
    const cam = el.dataset.src || el.dataset.camWhich;
    if (cam !== "both" && !c.camera.names.includes(cam)) el.hidden = true;
  });
  if (c.camera.names.length < 2) $("cam-which").hidden = true;
  for (const cam of c.camera.names) {
    const name = c.camera.labels[cam] || cam;
    document.querySelectorAll(`.cam-label-${cam}`).forEach((el) => { el.textContent = name; });
    $(`${camId(cam + ".color")}`).alt = `${name} colour`;
    $(`${camId(cam + ".depth")}`).alt = `${name} depth`;
  }
  buildRobot();
  connect();
  requestAnimationFrame(frame);
}

main();
