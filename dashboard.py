"""Live judging dashboard:  python dashboard.py  ->  http://127.0.0.1:8050

* live arena with the model's placement heatmap overlaid, elixir, card probabilities
* win-rate progression from Epoch 1 to the final checkpoint
* training curves + per-epoch placement heatmap scrubber
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading

from flask import Flask, jsonify, request, send_file

from crbot.agent import LIVE_FRAME
from crbot.config import ROOT
from crbot.runlog import CKPT_DIR, LIVE, METRICS, RUNS, WINRATE, read

app = Flask(__name__)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


# ------------------------------------------------------------------------------- security
@app.before_request
def _guard():
    """The dashboard can start a process that drives the emulator, so only this machine's own
    browser tab may use it:
    * Host must be loopback  -> blocks DNS-rebinding (evil.com resolving to 127.0.0.1)
    * POSTs must be JSON and same-origin -> a cross-site page can't trigger Start (CSRF): a JSON
      POST needs a CORS preflight, which this server never approves."""
    host = (request.host or "").rsplit(":", 1)[0]
    if host not in LOCAL_HOSTS:
        return jsonify({"ok": False, "error": "forbidden host"}), 403
    if request.method == "POST":
        if not request.is_json:
            return jsonify({"ok": False, "error": "JSON body required"}), 415
        origin = request.headers.get("Origin")
        if origin and origin.split("://", 1)[-1].rsplit(":", 1)[0] not in LOCAL_HOSTS:
            return jsonify({"ok": False, "error": "cross-origin request refused"}), 403
    return None


@app.after_request
def _headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"                     # no clickjacking of the Start button
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; "
                                               "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                               "connect-src 'self'; frame-ancestors 'none'")
    return resp


# ------------------------------------------------------------- start / stop autonomous play
GAME_LOG = RUNS / "game.log"
_proc: subprocess.Popen | None = None
_mode = None
_lock = threading.Lock()


def _checkpoint():
    for name in ("rl_latest.pt", "bc_best.pt"):
        if (CKPT_DIR / name).exists():
            return CKPT_DIR / name
    return None


def _running() -> bool:
    return _proc is not None and _proc.poll() is None


@app.post("/api/start")
def start():
    """Launch autonomous play: the script opens Training Camp itself, then plays and restarts."""
    global _proc, _mode
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "expected a JSON object"}), 400
    mode = body.get("mode", "crnet")
    try:
        matches = max(1, min(int(body.get("matches", 5)), 100))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "matches must be a number 1-100"}), 400
    with _lock:
        if _running():
            return jsonify({"ok": False, "error": f"already running ({_mode})"}), 409
        if mode == "crnet":
            ck = _checkpoint()
            if ck is None:
                return jsonify({"ok": False, "error": "no trained checkpoint yet - train first or pick Teacher"}), 400
            cmd = [sys.executable, "-u", "play.py", "--ckpt", str(ck), "--matches", str(matches), "--auto-restart"]
        elif mode == "teacher":
            cmd = [sys.executable, "-u", "teach.py", "--matches", str(matches), "--auto-restart"]
        else:
            return jsonify({"ok": False, "error": "mode must be crnet or teacher"}), 400
        RUNS.mkdir(parents=True, exist_ok=True)
        with open(GAME_LOG, "w", encoding="utf-8") as log:     # the child keeps its own handle
            _proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _mode = mode
    return jsonify({"ok": True, "mode": mode, "matches": matches, "cmd": " ".join(cmd[2:])})


@app.post("/api/stop")
def stop():
    with _lock:
        if not _running():
            return jsonify({"ok": True, "was_running": False})
        # kill the whole tree: the player also owns adb screenrecord + ffmpeg children
        if sys.platform == "win32":    # kill the whole tree: the player owns adb screenrecord + ffmpeg children
            subprocess.run(["taskkill", "/PID", str(_proc.pid), "/T", "/F"], capture_output=True)
        else:
            _proc.terminate()
        _proc.wait(timeout=10)
    return jsonify({"ok": True, "was_running": True})


@app.get("/api/run")
def run_status():
    tail = []
    if GAME_LOG.exists():
        lines = [ln for ln in GAME_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.strip() and "warn" not in ln.lower()]
        tail = lines[-6:]
    ck = _checkpoint()
    return jsonify({"running": _running(), "mode": _mode, "exit": None if _proc is None else _proc.poll(),
                    "checkpoint": ck.name if ck else None, "log": tail})


@app.get("/api/live")
def live():
    try:
        return jsonify(json.loads(LIVE.read_text()))
    except Exception:
        return jsonify({})


@app.get("/api/metrics")
def metrics():
    return jsonify({"metrics": read(METRICS), "winrate": read(WINRATE)})


@app.get("/frame.jpg")
def frame():
    if not LIVE_FRAME.exists():
        return ("", 404)
    r = send_file(LIVE_FRAME, mimetype="image/jpeg", max_age=0)
    r.headers["Cache-Control"] = "no-store"
    return r


@app.get("/")
def index():
    return PAGE


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CRNet - live</title>
<style>
:root{--bg:#0f1220;--panel:#181c2f;--ink:#e8eaf6;--mute:#8b90b0;--acc:#7c8cff;--good:#3ddc97;--bad:#ff6b6b;--elx:#d65cf0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,Segoe UI,sans-serif}
header{padding:14px 22px;border-bottom:1px solid #262b45;display:flex;gap:18px;align-items:baseline}
h1{font-size:18px;margin:0}header span{color:var(--mute)}
main{display:grid;grid-template-columns:300px 1fr;gap:16px;padding:16px}
.panel{background:var(--panel);border-radius:10px;padding:14px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 10px}
#arenaWrap{position:relative;width:270px;height:480px;background:#000;border-radius:6px;overflow:hidden}
#arenaWrap img,#arenaWrap canvas{position:absolute;inset:0;width:270px;height:480px}
.bar{height:14px;background:#262b45;border-radius:7px;overflow:hidden;margin:4px 0}
.bar>div{height:100%;background:var(--acc)}
.row{display:flex;justify-content:space-between;color:var(--mute);font-size:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
canvas.chart{width:100%;height:230px}
.big{font-size:26px;font-weight:600}
input[type=range]{width:100%}
#ctl{margin-left:auto;display:flex;gap:8px;align-items:center}
#ctl select,#ctl input{background:#262b45;color:var(--ink);border:1px solid #3a3f5c;border-radius:6px;padding:6px 8px;font:inherit}
#ctl input{width:60px}
#ctl button{border:0;border-radius:6px;padding:8px 16px;font:600 14px system-ui;cursor:pointer;color:#0f1220}
#startBtn{background:var(--good)}#stopBtn{background:var(--bad)}
#ctl button:disabled{opacity:.35;cursor:default}
:focus-visible{outline:3px solid #ffd166;outline-offset:2px}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
table.wr{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}table.wr th,table.wr td{text-align:left;padding:3px 6px;border-bottom:1px solid #262b45}table.wr th{color:var(--mute);font-weight:600}
@media (prefers-reduced-motion: reduce){*{transition:none!important;animation:none!important;scroll-behavior:auto!important}}
#runLog{font:12px/1.5 ui-monospace,Consolas,monospace;color:var(--mute);white-space:pre-wrap;margin:0;max-height:110px;overflow:auto}
</style></head><body>
<header><h1>CRNet &middot; Clash Royale agent</h1><span id="status" role="status" aria-live="polite">waiting for agent&hellip;</span>
 <div id="ctl" role="group" aria-label="Run controls"><label for="mode" class="sr-only">Who plays</label><select id="mode"><option value="crnet">CRNet (trained model)</option><option value="teacher">Scripted teacher</option></select>
  <label for="nMatch" style="color:var(--mute)">matches</label> <input id="nMatch" type="number" min="1" max="100" value="5">
  <button id="startBtn" type="button">&#9654; Start game</button><button id="stopBtn" type="button" disabled>&#9632; Stop</button></div></header>
<div class="panel" style="margin:16px 16px 0"><h2>Autonomous run <span id="runState" style="text-transform:none;letter-spacing:0"></span></h2><pre id="runLog" aria-live="polite" tabindex="0">Press Start: the agent opens Training Camp in BlueStacks and plays on its own.</pre></div>
<main id="main">
 <div class="panel">
  <h2>Live board + placement heatmap</h2>
  <div id="arenaWrap"><img id="frame" alt="Live BlueStacks screen of the current match"><canvas id="heat" width="270" height="480" role="img" aria-label="Placement heatmap of where the agent wants to drop its next card"></canvas></div>
  <div style="margin-top:10px"><div class="row"><span>Elixir</span><span id="elx">-</span></div>
   <div class="bar"><div id="elxBar" style="background:var(--elx);width:0"></div></div></div>
  <h2 style="margin-top:12px">Action probabilities</h2><div id="probs" aria-live="off"></div>
  <div class="row" style="margin-top:8px"><span>Value estimate</span><span id="val">-</span></div>
 </div>
 <div>
  <div class="grid">
   <div class="panel"><h2>Win rate by epoch</h2><div class="big" id="wrNow">-</div><canvas class="chart" id="wr" role="img" aria-label="Line chart of win rate by epoch; the same numbers are in the table below"></canvas>
    <table class="wr" id="wrTable"><caption class="sr-only">Win rate by checkpoint epoch with 95% Wilson interval</caption><thead><tr><th scope="col">Stage</th><th scope="col">Epoch</th><th scope="col">Win rate</th><th scope="col">W-L-D</th><th scope="col">95% CI</th></tr></thead><tbody><tr><td colspan="5">no evaluations yet</td></tr></tbody></table></div>
   <div class="panel"><h2>Imitation training curves</h2><canvas class="chart" id="curves" role="img" aria-label="Imitation training curves: validation loss, tile top-5 and card accuracy per epoch"></canvas></div>
  </div>
  <div class="grid" style="margin-top:16px">
   <div class="panel"><h2>Placement heatmap by epoch (validation)</h2>
     <div style="display:flex;gap:16px;align-items:flex-start"><canvas id="epHeat" width="180" height="320" role="img" aria-label="Validation placement heatmap for the selected epoch" style="border-radius:6px;background:#000"></canvas>
     <div style="flex:1"><label for="epSlider" class="sr-only">Epoch</label><input type="range" id="epSlider" min="0" max="0" value="0"><div class="big" id="epLabel" aria-live="polite">-</div>
     <div class="row"><span>tile top-1 / top-5</span><span id="epAcc">-</span></div>
     <div class="row"><span>card accuracy (plays)</span><span id="epCard">-</span></div></div></div></div>
   <div class="panel"><h2>RL (PPO) updates</h2><canvas class="chart" id="rl" role="img" aria-label="PPO updates: policy entropy and KL divergence to the imitation model"></canvas></div>
  </div>
 </div>
</main>
<script>
const NAMES=["Card 1","Card 2","Card 3","Card 4","Wait"];
function heatColor(v){v=Math.min(1,v);return `rgba(255,${Math.round(200-180*v)},40,${0.15+0.7*v})`}
function drawHeat(ctx,h,W,H,clear=true,mark=-1){if(clear)ctx.clearRect(0,0,W,H);if(!h)return;
 const rows=h.length,cols=h[0].length,cw=W/cols,ch=H/rows;let mx=0;h.forEach(r=>r.forEach(v=>mx=Math.max(mx,v)));
 for(let r=0;r<rows;r++)for(let c=0;c<cols;c++){const v=h[r][c]/(mx||1);if(v<0.03)continue;ctx.fillStyle=heatColor(v);ctx.fillRect(c*cw,r*ch,cw,ch)}
 if(mark>=0){const r=Math.floor(mark/cols),c=mark%cols;ctx.strokeStyle="#3ddc97";ctx.lineWidth=3;ctx.strokeRect(c*cw,r*ch,cw,ch)}}
function line(cv,series,opts={}){const ctx=cv.getContext("2d"),W=cv.width=cv.clientWidth*2,H=cv.height=cv.clientHeight*2;ctx.scale(1,1);
 ctx.clearRect(0,0,W,H);const pad=60;const xs=series.flatMap(s=>s.pts.map(p=>p[0])),ys=series.flatMap(s=>s.pts.map(p=>p[1]));
 if(!xs.length){ctx.fillStyle="#8b90b0";ctx.font="26px system-ui";ctx.fillText("no data yet",pad,H/2);return}
 const x0=Math.min(...xs),x1=Math.max(...xs,x0+1),y0=opts.y0??Math.min(...ys),y1=opts.y1??Math.max(...ys,y0+1e-6);
 const X=x=>pad+(x-x0)/(x1-x0)*(W-pad*1.5),Y=y=>H-pad+(-(y-y0)/(y1-y0))*(H-pad*1.6);
 ctx.strokeStyle="#262b45";ctx.fillStyle="#8b90b0";ctx.font="22px system-ui";ctx.lineWidth=1;
 for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;ctx.beginPath();ctx.moveTo(pad,Y(y));ctx.lineTo(W-pad/2,Y(y));ctx.stroke();ctx.fillText(opts.pct?Math.round(y*100)+"%":y.toFixed(2),4,Y(y)+7)}
 ctx.fillText("epoch "+x0,pad,H-14);ctx.fillText("epoch "+x1,W-pad*2.2,H-14);
 series.forEach((s,i)=>{ctx.strokeStyle=s.color;ctx.fillStyle=s.color;ctx.lineWidth=4;ctx.beginPath();
  s.pts.forEach((p,j)=>j?ctx.lineTo(X(p[0]),Y(p[1])):ctx.moveTo(X(p[0]),Y(p[1])));ctx.stroke();
  s.pts.forEach(p=>{ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),6,0,7);ctx.fill()});
  ctx.fillText(s.name,pad+10+i*200,30)})}
async function pollLive(){try{const d=await (await fetch("/api/live")).json();if(d.t){
 const age=Date.now()/1000-d.t;document.getElementById("status").textContent=age<5?`LIVE · ${d.mode=="teacher"?"scripted teacher collecting demos":"CRNet playing"} · match t=${d.t_match}s`:`last update ${Math.round(age)}s ago`;
 document.getElementById("frame").src="/frame.jpg?"+d.t;
 drawHeat(document.getElementById("heat").getContext("2d"),d.heatmap,270,480,true,d.tile);
 document.getElementById("elx").textContent=d.elixir.toFixed(1);document.getElementById("elxBar").style.width=(d.elixir*10)+"%";
 document.getElementById("val").textContent=d.value.toFixed(3);
 document.getElementById("probs").innerHTML=d.probs.map((p,i)=>`<div class="row"><span>${NAMES[i]}${i==d.card?" &#9664; played":""}</span><span>${(p*100).toFixed(1)}%</span></div><div class="bar"><div style="width:${p*100}%;${i==d.card?"background:var(--good)":""}"></div></div>`).join("")}}catch(e){}
 setTimeout(pollLive,500)}
let bcRows=[];
async function pollMetrics(){try{const {metrics,winrate}=await (await fetch("/api/metrics")).json();
 bcRows=metrics.filter(r=>r.stage=="bc");const rl=metrics.filter(r=>r.stage=="rl");
 const evalBC=winrate.filter(r=>r.stage=="bc").map(r=>[r.epoch,r.win_rate]).sort((a,b)=>a[0]-b[0]);
 const rlWR=winrate.filter(r=>r.stage=="rl").map(r=>[r.epoch,r.win_rate]).sort((a,b)=>a[0]-b[0]);
 line(document.getElementById("wr"),[{name:"BC eval",color:"#7c8cff",pts:evalBC},{name:"RL rolling",color:"#3ddc97",pts:rlWR}],{y0:0,y1:1,pct:true});
 fillWrTable(winrate);
 const last=[...evalBC,...rlWR].sort((a,b)=>a[0]-b[0]).pop();document.getElementById("wrNow").textContent=last?`${Math.round(last[1]*100)}% @ epoch ${last[0]}`:"-";
 line(document.getElementById("curves"),[{name:"val loss",color:"#ff6b6b",pts:bcRows.map(r=>[r.epoch,r.val_loss])},
  {name:"tile top-5",color:"#3ddc97",pts:bcRows.map(r=>[r.epoch,r.val_place_top5])},{name:"card acc",color:"#7c8cff",pts:bcRows.map(r=>[r.epoch,r.val_play_acc])}],{y0:0});
 line(document.getElementById("rl"),[{name:"entropy",color:"#7c8cff",pts:rl.map(r=>[r.epoch,r.entropy])},{name:"KL to BC",color:"#ff6b6b",pts:rl.map(r=>[r.epoch,r.kl_bc])}],{y0:0});
 const s=document.getElementById("epSlider"),atEnd=+s.value>=+s.max;s.max=Math.max(0,bcRows.length-1);if(atEnd)s.value=s.max;showEpoch()}catch(e){console.error(e)}
 setTimeout(pollMetrics,5000)}
function esc(v){return String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c])}
function fillWrTable(rows){const b=document.querySelector("#wrTable tbody");rows=[...rows].sort((a,b)=>(a.stage>b.stage)-(a.stage<b.stage)||a.epoch-b.epoch);
 if(!rows.length){b.innerHTML='<tr><td colspan="5">no evaluations yet</td></tr>';return}
 b.innerHTML=rows.map(r=>{const ci=Array.isArray(r.ci95)?`${Math.round(r.ci95[0]*100)}-${Math.round(r.ci95[1]*100)}%`:"-";
  const n=k=>(r.results||[]).filter(x=>x==k).length,wld=r.results?`${n("win")}-${n("loss")}-${n("draw")}`:`n=${esc(r.matches)}`;
  return `<tr><td>${esc(r.stage)}</td><td>${esc(r.epoch)}</td><td>${Math.round(r.win_rate*100)}%</td><td>${wld}</td><td>${ci}</td></tr>`}).join("")}
function showEpoch(){const r=bcRows[+document.getElementById("epSlider").value];if(!r)return;
 const ctx=document.getElementById("epHeat").getContext("2d");ctx.fillStyle="#000";ctx.fillRect(0,0,180,320);
 ctx.strokeStyle="#3a3f5c";ctx.strokeRect(0,320*15/32,180,320*2/32);drawHeat(ctx,r.heatmap,180,320,false);
 document.getElementById("epLabel").textContent="Epoch "+r.epoch;document.getElementById("epHeat").setAttribute("aria-label",`Validation placement heatmap at epoch ${r.epoch}`);
 document.getElementById("epAcc").textContent=`${(r.val_place_top1*100).toFixed(1)}% / ${(r.val_place_top5*100).toFixed(1)}%`;
 document.getElementById("epCard").textContent=`${(r.val_play_acc*100).toFixed(1)}%`}
const $=id=>document.getElementById(id);
async function pollRun(){try{const r=await (await fetch("/api/run")).json();
 $("startBtn").disabled=r.running;$("stopBtn").disabled=!r.running;
 $("runState").textContent=r.running?`- running (${r.mode=="teacher"?"scripted teacher":"CRNet "+(r.checkpoint||"")})`:(r.exit===null||r.exit===undefined?`- idle, model: ${r.checkpoint||"none trained yet"}`:`- finished (exit ${r.exit})`);
 if(r.log&&r.log.length)$("runLog").textContent=r.log.join("\n")}catch(e){}
 setTimeout(pollRun,1500)}
$("startBtn").onclick=async()=>{$("startBtn").disabled=true;
 const r=await (await fetch("/api/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:$("mode").value,matches:+$("nMatch").value})})).json();
 $("runLog").textContent=r.ok?`Starting ${r.cmd} ...`:"Could not start: "+r.error;if(!r.ok)$("startBtn").disabled=false};
$("stopBtn").onclick=async()=>{$("stopBtn").disabled=true;await fetch("/api/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});$("runLog").textContent="Stopped."};
document.getElementById("epSlider").oninput=showEpoch;pollLive();pollMetrics();pollRun();
</script></body></html>"""

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    app.run("127.0.0.1", ap.parse_args().port, debug=False, threaded=True)
