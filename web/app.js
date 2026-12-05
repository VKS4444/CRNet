"use strict";
// CRNet live dashboard. Polls the local Flask API; no external scripts (CSP: script-src 'self').

const NAMES = ["Card 1", "Card 2", "Card 3", "Card 4", "Wait"];
const $ = (id) => document.getElementById(id);
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;

// ------------------------------------------------------------------ drawing helpers
function heatColor(v) {
  v = Math.min(1, v);
  return `rgba(255,${Math.round(200 - 180 * v)},40,${0.15 + 0.7 * v})`;
}

function drawHeat(ctx, h, W, H, clear = true, mark = -1) {
  if (clear) ctx.clearRect(0, 0, W, H);
  if (!h) return;
  const rows = h.length, cols = h[0].length, cw = W / cols, ch = H / rows;
  const mx = Math.max(...h.flat()) || 1;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = h[r][c] / mx;
      if (v < 0.03) continue;
      ctx.fillStyle = heatColor(v);
      ctx.fillRect(c * cw, r * ch, cw, ch);
    }
  }
  if (mark >= 0) {
    ctx.strokeStyle = "#3ddc97";
    ctx.lineWidth = 3;
    ctx.strokeRect((mark % cols) * cw, Math.floor(mark / cols) * ch, cw, ch);
  }
}

/** Line chart. series: [{name, color, pts: [[x, y]], dash?}], opts: {y0, y1, pct, hlines: [{y, name, color}]} */
function line(cv, series, opts = {}) {
  const ctx = cv.getContext("2d");
  const W = (cv.width = cv.clientWidth * 2), H = (cv.height = cv.clientHeight * 2);
  ctx.clearRect(0, 0, W, H);
  const pad = 60;
  const hl = opts.hlines || [];
  const xs = series.flatMap((s) => s.pts.map((p) => p[0]));
  const ys = series.flatMap((s) => s.pts.map((p) => p[1])).concat(hl.map((h) => h.y));
  ctx.font = "22px system-ui";
  if (!xs.length) {
    ctx.fillStyle = "#a3a8c7";
    ctx.fillText("no data yet", pad, H / 2);
    return;
  }
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  const y0 = opts.y0 ?? Math.min(...ys), y1 = opts.y1 ?? Math.max(...ys, y0 + 1e-6);
  const X = (x) => pad + ((x - x0) / (x1 - x0)) * (W - pad * 1.5);
  const Y = (y) => H - pad - ((y - y0) / (y1 - y0)) * (H - pad * 1.6);
  ctx.strokeStyle = "#262b45"; ctx.fillStyle = "#a3a8c7"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = y0 + ((y1 - y0) * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad, Y(y)); ctx.lineTo(W - pad / 2, Y(y)); ctx.stroke();
    ctx.fillText(opts.pct ? Math.round(y * 100) + "%" : y.toFixed(1), 4, Y(y) + 7);
  }
  ctx.fillText("epoch " + x0, pad, H - 14);
  ctx.fillText("epoch " + x1, W - pad * 2.2, H - 14);
  hl.forEach((h) => {
    ctx.setLineDash([10, 8]); ctx.strokeStyle = h.color; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(pad, Y(h.y)); ctx.lineTo(W - pad / 2, Y(h.y)); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = h.color; ctx.fillText(h.name, W - pad * 3.2, Y(h.y) - 8);
  });
  series.forEach((s, i) => {
    ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = 4;
    ctx.beginPath();
    s.pts.forEach((p, j) => (j ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))));
    ctx.stroke();
    s.pts.forEach((p) => { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 5, 0, 7); ctx.fill(); });
    ctx.fillText(s.name, pad + 10 + i * 230, 30);
  });
}

/** Fill a <tbody> safely (textContent only, no HTML injection). */
function fillTable(tbody, rows, empty) {
  tbody.replaceChildren();
  if (!rows.length) rows = [[empty]];
  rows.forEach((cells) => {
    const tr = document.createElement("tr");
    cells.forEach((v) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (cells.length === 1) td.colSpan = 5;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

// ------------------------------------------------------------------ live board
function showProbs(probs, played) {
  const box = $("probs");
  box.replaceChildren();
  probs.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "row";
    const name = document.createElement("span");
    name.textContent = NAMES[i] + (i === played ? " ◀ played" : "");
    const val = document.createElement("span");
    val.textContent = pct(p, 1);
    row.append(name, val);
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.style.width = pct(p);
    if (i === played) fill.className = "played";
    bar.appendChild(fill);
    box.append(row, bar);
  });
}

async function pollLive() {
  try {
    const d = await (await fetch("/api/live")).json();
    if (d.t) {
      const age = Date.now() / 1000 - d.t;
      const who = d.mode === "teacher" ? "scripted teacher collecting demos" : "CRNet playing";
      $("status").textContent = age < 5 ? `LIVE · ${who} · match t=${d.t_match}s` : `last update ${Math.round(age)}s ago`;
      $("frame").src = "/frame.jpg?" + d.t;
      drawHeat($("heat").getContext("2d"), d.heatmap, 270, 480, true, d.tile);
      $("elx").textContent = d.elixir.toFixed(1);
      $("elxBar").style.width = d.elixir * 10 + "%";
      $("val").textContent = d.value.toFixed(3);
      showProbs(d.probs, d.card);
    }
  } catch (e) { /* agent not running yet */ }
  setTimeout(pollLive, 500);
}

// ------------------------------------------------------------------ training + evaluation
let bcRows = [];

function showWinrate(winrate, teacher) {
  const bc = winrate.filter((r) => r.stage === "bc").map((r) => [r.epoch, r.win_rate]).sort((a, b) => a[0] - b[0]);
  const rl = winrate.filter((r) => r.stage === "rl").map((r) => [r.epoch, r.win_rate]).sort((a, b) => a[0] - b[0]);
  const hl = teacher ? [{ y: teacher.win_rate, name: "teacher (live)", color: "#ffd166" }] : [];
  line($("wr"), [{ name: "CRNet eval", color: "#7c8cff", pts: bc }, { name: "RL rolling", color: "#3ddc97", pts: rl }],
       { y0: 0, y1: 1, pct: true, hlines: hl });
  const last = [...bc, ...rl].sort((a, b) => a[0] - b[0]).pop();
  $("wrNow").textContent = last ? `${pct(last[1])} @ epoch ${last[0]}` : "-";
  const rows = [...winrate].sort((a, b) => (a.stage > b.stage) - (a.stage < b.stage) || a.epoch - b.epoch).map((r) => {
    const n = (k) => (r.results || []).filter((x) => x === k).length;
    const wld = r.results ? `${n("win")}-${n("loss")}-${n("draw")}` : `n=${r.matches}`;
    const ci = Array.isArray(r.ci95) ? `${pct(r.ci95[0])}–${pct(r.ci95[1])}` : "-";
    return [r.stage, String(r.epoch), pct(r.win_rate), wld, ci];
  });
  fillTable($("wrTable").tBodies[0], rows, "no live evaluations yet: run evaluate.py --baseline --every 5");
  $("teacherNote").textContent = teacher
    ? `Scripted teacher in live Training Camp: ${teacher.win}W-${teacher.loss}L-${teacher.draw}D (${pct(teacher.win_rate)}, 95% CI ${pct(teacher.ci95[0])}–${pct(teacher.ci95[1])}).`
    : "";
}

function showOffline(ev) {
  if (!ev) return;
  const rows = ev.rows;
  const named = Object.fromEntries(rows.map((r) => [r.name, r]));
  const epochs = rows.filter((r) => r.name === "untrained" || r.name.startsWith("bc_epoch")).sort((a, b) => a.epoch - b.epoch);
  const hl = ["random", "naive prior"].filter((n) => named[n])
    .map((n, i) => ({ y: named[n].play_acc, name: `${n} (slot)`, color: i ? "#a3a8c7" : "#6b7090" }));
  line($("off"), [
    { name: "card slot acc", color: "#3ddc97", pts: epochs.map((r) => [r.epoch, r.play_acc]) },
    { name: "tile top-5", color: "#7c8cff", pts: epochs.map((r) => [r.epoch, r.tile_top5]) },
  ], { y0: 0, y1: 1, pct: true, hlines: hl });
  const show = ["random", "naive prior", "untrained", "bc_best"].filter((n) => named[n]);
  fillTable($("offTable").tBodies[0], show.map((n) => {
    const r = named[n];
    const label = n === "bc_best" ? `CRNet final (epoch ${r.epoch})` : n === "untrained" ? "CRNet epoch 0" : n;
    return [label, pct(r.play_acc), pct(r.tile_top5), pct(r.near2), `${r.tile_err.toFixed(2)} tiles`];
  }), "run evaluate_offline.py");
}

async function pollMetrics() {
  try {
    const { metrics, winrate, offline, teacher } = await (await fetch("/api/metrics")).json();
    bcRows = metrics.filter((r) => r.stage === "bc");
    const rl = metrics.filter((r) => r.stage === "rl");
    showWinrate(winrate, teacher);
    showOffline(offline);
    line($("curves"), [
      { name: "val loss ÷10", color: "#ff6b6b", pts: bcRows.map((r) => [r.epoch, r.val_loss / 10]) },
      { name: "tile top-5", color: "#3ddc97", pts: bcRows.map((r) => [r.epoch, r.val_place_top5]) },
      { name: "card acc", color: "#7c8cff", pts: bcRows.map((r) => [r.epoch, r.val_play_acc]) },
    ], { y0: 0 });
    line($("rl"), [
      { name: "entropy", color: "#7c8cff", pts: rl.map((r) => [r.epoch, r.entropy]) },
      { name: "KL to BC", color: "#ff6b6b", pts: rl.map((r) => [r.epoch, r.kl_bc]) },
    ], { y0: 0 });
    const s = $("epSlider"), atEnd = +s.value >= +s.max;
    s.max = Math.max(0, bcRows.length - 1);
    if (atEnd) s.value = s.max;
    showEpoch();
  } catch (e) { console.error(e); }
  setTimeout(pollMetrics, 5000);
}

function showEpoch() {
  const r = bcRows[+$("epSlider").value];
  if (!r) return;
  const ctx = $("epHeat").getContext("2d");
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 180, 320);
  ctx.strokeStyle = "#3a3f5c"; ctx.strokeRect(0, (320 * 15) / 32, 180, (320 * 2) / 32);   // the river
  drawHeat(ctx, r.heatmap, 180, 320, false);
  $("epLabel").textContent = "Epoch " + r.epoch;
  $("epHeat").setAttribute("aria-label", `Validation placement heatmap at epoch ${r.epoch}`);
  $("epAcc").textContent = `${pct(r.val_place_top1, 1)} / ${pct(r.val_place_top5, 1)}`;
  $("epCard").textContent = pct(r.val_play_acc, 1);
}

// ------------------------------------------------------------------ start / stop
async function pollRun() {
  try {
    const r = await (await fetch("/api/run")).json();
    $("startBtn").disabled = r.running;
    $("stopBtn").disabled = !r.running;
    const who = r.mode === "teacher" ? "scripted teacher" : "CRNet " + (r.checkpoint || "");
    $("runState").textContent = r.running ? `- running (${who})`
      : r.exit === null || r.exit === undefined ? `- idle, model: ${r.checkpoint || "none trained yet"}`
      : `- finished (exit ${r.exit})`;
    if (r.log && r.log.length) $("runLog").textContent = r.log.join("\n");
  } catch (e) { /* server restarting */ }
  setTimeout(pollRun, 1500);
}

const postJSON = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

document.addEventListener("DOMContentLoaded", () => {
  $("startBtn").addEventListener("click", async () => {
    $("startBtn").disabled = true;
    const r = await (await postJSON("/api/start", { mode: $("mode").value, matches: +$("nMatch").value })).json();
    $("runLog").textContent = r.ok ? `Starting ${r.cmd} ...` : "Could not start: " + r.error;
    if (!r.ok) $("startBtn").disabled = false;
  });
  $("stopBtn").addEventListener("click", async () => {
    $("stopBtn").disabled = true;
    await postJSON("/api/stop", {});
    $("runLog").textContent = "Stopped.";
  });
  $("epSlider").addEventListener("input", showEpoch);
  pollLive();
  pollMetrics();
  pollRun();
});
