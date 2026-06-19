#!/usr/bin/env python3
"""Live imatrix heatmap dashboard for ForgeQuant/DS4.

Run:
  python3 brain_live.py 8071

The dashboard is read-only. It polls .dat snapshots written by ds4-server
--imatrix-out and renders layer/expert heatmaps, layer rankings, and optional
baseline deltas.
"""

import datetime
import html
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import forge_imatrix


HERE = os.path.dirname(os.path.abspath(__file__))


def _default_models_dir():
    for rel in ("Beep/ds4-models", "BEEP/ds4-models", "ds4-models"):
        path = os.path.expanduser(os.path.join("~", rel))
        if os.path.isdir(path):
            return path
    return os.path.expanduser("~/ds4-models")


MODELS_DIR = os.path.expanduser(os.environ.get("MODELS_DIR") or _default_models_dir())
DEFAULT_LIVE_SHORT = os.path.join(MODELS_DIR, "mixed_local_live_reasoning.dat")
DEFAULT_LIVE_LONG = os.path.join(MODELS_DIR, "mixed_local_live_reasoning_long.dat")
DEFAULT_LIVE = DEFAULT_LIVE_LONG if os.path.exists(DEFAULT_LIVE_LONG) else DEFAULT_LIVE_SHORT
DEFAULT_BASELINE = os.path.join(MODELS_DIR, "mixed_local_prompt.dat")


def _is_inside(path, root):
    try:
        path = os.path.realpath(path)
        root = os.path.realpath(root)
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def resolve_dat(value):
    value = os.path.expanduser(value or "")
    candidates = []
    if value:
        candidates.append(value)
        if not os.path.isabs(value):
            candidates.append(os.path.join(MODELS_DIR, os.path.basename(value)))
    for path in candidates:
        if not path.endswith(".dat"):
            continue
        real = os.path.realpath(path)
        if _is_inside(real, MODELS_DIR) and os.path.exists(real):
            return real
    return None


def list_dats():
    out = []
    for root, dirs, files in os.walk(MODELS_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "DeepSeek-V4-Flash-FP")]
        for name in files:
            if not name.endswith(".dat"):
                continue
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            out.append({
                "path": path,
                "name": os.path.relpath(path, MODELS_DIR),
                "size_mb": round(st.st_size / 1e6, 1),
                "mtime": int(st.st_mtime),
                "mtime_text": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def layer_rows(stats, baseline=None):
    diffs = {}
    if baseline:
        try:
            diffs = {r["layer"]: r for r in forge_imatrix.diff_cached(baseline, stats)}
        except Exception:
            diffs = {}
    rows = []
    for row in stats.get("layers", []):
        lid = row["layer"]
        d = diffs.get(lid, {})
        rows.append({
            "layer": lid,
            "share": row.get("share", 0.0),
            "sens_share": row.get("sens_share", 0.0),
            "active": row.get("active", 0),
            "delta_share": d.get("share_delta", 0.0),
            "cosine": d.get("cosine"),
            "top_experts": row.get("top_experts", [])[:6],
        })
    return rows


def stats_payload(dat_path, baseline_path=None):
    st = os.stat(dat_path)
    stats = forge_imatrix.cached_stats(dat_path)
    baseline = forge_imatrix.cached_stats(baseline_path) if baseline_path else None
    top = sorted(stats["layers"], key=lambda r: -r["share"])[:12]
    return {
        "path": dat_path,
        "name": os.path.relpath(dat_path, MODELS_DIR),
        "size_mb": round(st.st_size / 1e6, 1),
        "mtime": int(st.st_mtime),
        "age_s": round(time.time() - st.st_mtime, 1),
        "dataset": stats.get("dataset"),
        "n_layers": stats.get("n_layers"),
        "n_experts": stats.get("n_experts"),
        "families": stats.get("families"),
        "hot_layers": stats.get("hot_layers", [])[:12],
        "sens_layers": stats.get("sens_layers", [])[:12],
        "top": [{"layer": r["layer"], "share": r["share"], "sens_share": r.get("sens_share", 0.0)}
                for r in top],
        "layers": stats.get("layers", []),
        "ranking": layer_rows(stats, baseline),
        "baseline": os.path.relpath(baseline_path, MODELS_DIR) if baseline_path else None,
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DS4 Brain Live</title>
<style>
:root {
  --bg: #f6f7f2;
  --ink: #161713;
  --muted: #666b5f;
  --line: #d7d9ce;
  --panel: #ffffff;
  --accent: #0f766e;
  --warn: #b45309;
  --hot: #b91c1c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font: 13px/1.35 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink);
  background: var(--bg);
}
header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--line);
  background: #fbfcf7;
  position: sticky;
  top: 0;
  z-index: 2;
}
h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0; }
.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
select, button {
  height: 32px;
  border: 1px solid var(--line);
  background: white;
  color: var(--ink);
  border-radius: 6px;
  padding: 0 10px;
  font: inherit;
}
button { cursor: pointer; min-width: 72px; }
button.active { background: var(--accent); color: white; border-color: var(--accent); }
main {
  display: grid;
  grid-template-columns: minmax(560px, 1fr) 360px;
  gap: 12px;
  padding: 12px;
}
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
}
.panel h2 {
  margin: 0;
  padding: 10px 12px;
  font-size: 13px;
  border-bottom: 1px solid var(--line);
  background: #fbfcf7;
}
.canvas-wrap { padding: 12px; }
canvas {
  display: block;
  width: 100%;
  height: auto;
  border: 1px solid #cfd3c6;
  background: #11130f;
  image-rendering: pixelated;
}
.metrics {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  padding: 12px;
}
.metric {
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 8px;
  min-height: 54px;
}
.metric .label { color: var(--muted); font-size: 11px; }
.metric .value { font-size: 17px; font-weight: 700; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 7px 8px; border-bottom: 1px solid #eceee7; text-align: right; font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; background: #fbfcf7; position: sticky; top: 57px; }
.bar {
  height: 8px;
  background: #eceee7;
  border-radius: 999px;
  overflow: hidden;
}
.fill { height: 100%; background: linear-gradient(90deg, #0f766e, #eab308, #b91c1c); }
.delta-pos { color: var(--hot); }
.delta-neg { color: var(--accent); }
.status { color: var(--muted); max-width: 520px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tooltip {
  position: fixed;
  pointer-events: none;
  background: #11130f;
  color: white;
  border-radius: 6px;
  padding: 7px 8px;
  font-size: 12px;
  display: none;
  z-index: 5;
  max-width: 280px;
}
@media (max-width: 980px) {
  main { grid-template-columns: 1fr; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
</head>
<body>
<header>
  <h1>DS4 Brain Live</h1>
  <div class="controls">
    <select id="dat"></select>
    <select id="baseline"></select>
    <select id="rate">
      <option value="1000">1s</option>
      <option value="2000" selected>2s</option>
      <option value="5000">5s</option>
      <option value="10000">10s</option>
    </select>
    <button id="toggle" class="active">Live</button>
  </div>
</header>
<main>
  <section class="panel">
    <h2>Expert Heat</h2>
    <div class="metrics">
      <div class="metric"><div class="label">Snapshot</div><div id="snap" class="value">-</div></div>
      <div class="metric"><div class="label">Age</div><div id="age" class="value">-</div></div>
      <div class="metric"><div class="label">Top Layer</div><div id="top" class="value">-</div></div>
      <div class="metric"><div class="label">Hot Set</div><div id="hot" class="value">-</div></div>
    </div>
    <div class="canvas-wrap">
      <canvas id="heat" width="1024" height="344"></canvas>
    </div>
  </section>
  <aside class="panel">
    <h2>Layer Ranking</h2>
    <table>
      <thead><tr><th>Layer</th><th>Share</th><th>Delta</th><th>Cos</th><th>Heat</th></tr></thead>
      <tbody id="rank"></tbody>
    </table>
  </aside>
</main>
<div id="tip" class="tooltip"></div>
<script>
const els = {
  dat: document.getElementById("dat"),
  baseline: document.getElementById("baseline"),
  rate: document.getElementById("rate"),
  toggle: document.getElementById("toggle"),
  snap: document.getElementById("snap"),
  age: document.getElementById("age"),
  top: document.getElementById("top"),
  hot: document.getElementById("hot"),
  heat: document.getElementById("heat"),
  rank: document.getElementById("rank"),
  tip: document.getElementById("tip"),
};
let live = true;
let timer = null;
let lastPayload = null;

function pct(x) { return (x * 100).toFixed(2) + "%"; }
function clsDelta(x) { return x > 0 ? "delta-pos" : (x < 0 ? "delta-neg" : ""); }
function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }
function heatColor(v, shareBoost) {
  const x = clamp(Math.pow(v, 0.68) * (0.55 + shareBoost * 2.2), 0, 1);
  const stops = [
    [18, 19, 15],
    [15, 118, 110],
    [234, 179, 8],
    [185, 28, 28],
    [255, 245, 157],
  ];
  const p = x * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(p));
  const t = p - i;
  const a = stops[i], b = stops[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * t);
  const g = Math.round(a[1] + (b[1] - a[1]) * t);
  const bl = Math.round(a[2] + (b[2] - a[2]) * t);
  return `rgb(${r},${g},${bl})`;
}
async function api(path) {
  const r = await fetch(path, {cache: "no-store"});
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}
async function loadList() {
  const data = await api("/api/list");
  const selectedDat = els.dat.value || data.default_dat;
  const selectedBase = els.baseline.value || data.default_baseline;
  const opts = data.items.map(x => `<option value="${x.path}">${x.name}</option>`).join("");
  els.dat.innerHTML = opts;
  els.baseline.innerHTML = `<option value="">No baseline</option>` + opts;
  els.dat.value = selectedDat;
  els.baseline.value = selectedBase || "";
}
function drawHeat(payload) {
  const c = els.heat;
  const ctx = c.getContext("2d");
  const rows = payload.layers || [];
  const nLayers = payload.n_layers || rows.length || 43;
  const nExperts = payload.n_experts || 256;
  const left = 44, top = 12, right = 10, bottom = 22;
  const cellW = (c.width - left - right) / nExperts;
  const cellH = (c.height - top - bottom) / nLayers;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#11130f";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "middle";
  for (const row of rows) {
    const y = top + row.layer * cellH;
    const shareBoost = row.share || 0;
    for (let e = 0; e < row.heat.length; e++) {
      const v = row.heat[e] || 0;
      ctx.fillStyle = heatColor(v, shareBoost);
      ctx.fillRect(left + e * cellW, y, Math.max(1, cellW), Math.max(1, cellH));
    }
    if (row.layer % 2 === 0) {
      ctx.fillStyle = "#e8eadf";
      ctx.fillText(String(row.layer).padStart(2, "0"), 12, y + cellH / 2);
    }
  }
  ctx.strokeStyle = "#cfd3c6";
  ctx.strokeRect(left, top, c.width - left - right, c.height - top - bottom);
  for (let x = 0; x <= 256; x += 32) {
    const px = left + x * cellW;
    ctx.strokeStyle = "rgba(255,255,255,.12)";
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, c.height - bottom);
    ctx.stroke();
    ctx.fillStyle = "#e8eadf";
    ctx.fillText(String(x), px + 2, c.height - 10);
  }
}
function renderRank(payload) {
  const rows = [...(payload.ranking || [])].sort((a, b) => b.share - a.share);
  const max = Math.max(...rows.map(r => r.share), 0.00001);
  els.rank.innerHTML = rows.slice(0, 18).map(r => {
    const d = r.delta_share || 0;
    const cos = r.cosine == null ? "-" : r.cosine.toFixed(3);
    return `<tr>
      <td>blk.${String(r.layer).padStart(2, "0")}</td>
      <td>${pct(r.share)}</td>
      <td class="${clsDelta(d)}">${d >= 0 ? "+" : ""}${pct(d)}</td>
      <td>${cos}</td>
      <td><div class="bar"><div class="fill" style="width:${(r.share / max * 100).toFixed(1)}%"></div></div></td>
    </tr>`;
  }).join("");
}
function render(payload) {
  lastPayload = payload;
  const top = payload.top && payload.top[0];
  els.snap.textContent = payload.name || "-";
  els.age.textContent = payload.age_s == null ? "-" : payload.age_s + "s";
  els.top.textContent = top ? `blk.${top.layer} ${pct(top.share)}` : "-";
  els.hot.textContent = (payload.hot_layers || []).slice(0, 6).join(",");
  drawHeat(payload);
  renderRank(payload);
}
async function refresh() {
  if (!live && lastPayload) return;
  const params = new URLSearchParams();
  params.set("dat", els.dat.value);
  if (els.baseline.value) params.set("baseline", els.baseline.value);
  render(await api("/api/stats?" + params.toString()));
}
function schedule() {
  clearInterval(timer);
  timer = setInterval(refresh, Number(els.rate.value));
}
els.toggle.onclick = () => {
  live = !live;
  els.toggle.classList.toggle("active", live);
  els.toggle.textContent = live ? "Live" : "Paused";
  if (live) refresh();
};
els.dat.onchange = refresh;
els.baseline.onchange = refresh;
els.rate.onchange = schedule;
els.heat.addEventListener("mousemove", ev => {
  if (!lastPayload) return;
  const rect = els.heat.getBoundingClientRect();
  const x = (ev.clientX - rect.left) / rect.width * els.heat.width;
  const y = (ev.clientY - rect.top) / rect.height * els.heat.height;
  const left = 44, top = 12, right = 10, bottom = 22;
  const w = els.heat.width - left - right;
  const h = els.heat.height - top - bottom;
  const layer = Math.floor((y - top) / (h / lastPayload.n_layers));
  const expert = Math.floor((x - left) / (w / lastPayload.n_experts));
  if (layer < 0 || expert < 0 || layer >= lastPayload.n_layers || expert >= lastPayload.n_experts) {
    els.tip.style.display = "none";
    return;
  }
  const row = lastPayload.layers.find(r => r.layer === layer);
  const v = row && row.heat ? row.heat[expert] : 0;
  els.tip.innerHTML = `blk.${layer} expert ${expert}<br>heat ${Number(v || 0).toFixed(3)}<br>share ${pct(row ? row.share : 0)}`;
  els.tip.style.left = (ev.clientX + 14) + "px";
  els.tip.style.top = (ev.clientY + 14) + "px";
  els.tip.style.display = "block";
});
els.heat.addEventListener("mouseleave", () => els.tip.style.display = "none");
(async function init() {
  await loadList();
  await refresh();
  schedule();
})();
</script>
</body>
</html>
"""


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def send_json(self, data, status=200):
        b = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            b = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if u.path == "/api/list":
            items = list_dats()
            default_dat = resolve_dat(DEFAULT_LIVE) or (items[0]["path"] if items else "")
            default_baseline = resolve_dat(DEFAULT_BASELINE) or ""
            self.send_json({"items": items, "default_dat": default_dat, "default_baseline": default_baseline})
            return
        if u.path == "/api/stats":
            q = parse_qs(u.query)
            dat = resolve_dat((q.get("dat") or [""])[0])
            baseline = resolve_dat((q.get("baseline") or [""])[0])
            if not dat:
                self.send_json({"error": "unknown dat"}, 404)
                return
            try:
                self.send_json(stats_payload(dat, baseline))
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        self.send_error(404, html.escape(u.path))


def main(argv):
    port = int(argv[0]) if argv else 8071
    print(f"brain-live -> http://127.0.0.1:{port}  (MODELS_DIR={MODELS_DIR})")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
