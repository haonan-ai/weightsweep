"""Self-contained, offline HTML5 audit dashboard generator with strict CSP and XSS protection."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from weightsweep import __version__
from weightsweep.models import ScanReport
from weightsweep.units import format_size


def json_for_inline_script(payload: Any) -> str:
    """Serialize data to JSON safely for embedding inside `<script>` tags.

    Escapes `<`, `>`, `&`, U+2028, and U+2029 so `</script>`, `<!--`, or HTML entities in
    arbitrary filenames can never break out of the script context.
    """
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html_report(report: ScanReport) -> str:
    """Render a standalone zero-CDN HTML storage audit report with strict offline CSP."""
    data_json = json_for_inline_script(report.to_dict())
    total_phys = html.escape(format_size(report.total_physical_bytes))
    safe_rec = html.escape(format_size(report.total_safe_reclaimable_bytes))
    total_rec = html.escape(format_size(report.total_reclaimable_bytes))
    shared_hl = html.escape(format_size(report.total_shared_hardlink_bytes))
    gen_at = html.escape(report.generated_at)

    csp = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="{csp}">
  <title>weightsweep Storage Audit Report — {total_phys}</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #263349;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --border: #334155;
      --accent: #38bdf8;
      --safe: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --shared: #a855f7;
    }}
    [data-theme="light"] {{
      --bg: #f8fafc;
      --panel: #ffffff;
      --panel-alt: #f1f5f9;
      --text: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #0284c7;
      --safe: #16a34a;
      --warn: #d97706;
      --danger: #dc2626;
      --shared: #7e22ce;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Ubuntu, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }}
    .container {{ max-width: 1240px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 22px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 1.45rem; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 0.88rem; }}
    button {{
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 7px 13px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 0.85rem;
    }}
    button:hover {{ border-color: var(--accent); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 1.65rem; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; }}
    .val-safe {{ color: var(--safe); }}
    .val-accent {{ color: var(--accent); }}
    .val-shared {{ color: var(--shared); }}
    .section {{ margin-bottom: 26px; }}
    h2 {{ font-size: 1.1rem; margin: 0 0 12px 0; }}
    .bar-track {{
      display: flex;
      height: 22px;
      border-radius: 8px;
      overflow: hidden;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      margin-bottom: 10px;
    }}
    .bar-seg {{ height: 100%; transition: opacity 0.15s; }}
    .bar-seg:hover {{ opacity: 0.85; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.83rem; color: var(--muted); }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    th, td {{
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
    }}
    th {{ background: var(--panel-alt); color: var(--muted); font-weight: 600; }}
    tr:last-child td {{ border-bottom: none; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
    }}
    .b-safe {{ background: rgba(34,197,94,0.16); color: var(--safe); }}
    .b-cache {{ background: rgba(56,189,248,0.16); color: var(--accent); }}
    .b-caution {{ background: rgba(168,85,247,0.16); color: var(--shared); }}
    .b-error {{ background: rgba(239,68,68,0.16); color: var(--danger); }}
    .b-warning {{ background: rgba(245,158,11,0.16); color: var(--warn); }}
    .b-info {{ background: rgba(56,189,248,0.16); color: var(--accent); }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
    input, select {{
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 7px 11px;
      border-radius: 7px;
      font-size: 0.86rem;
    }}
    input {{ flex: 1; min-width: 220px; }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82rem;
      background: var(--panel-alt);
      padding: 2px 6px;
      border-radius: 4px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>weightsweep v{html.escape(__version__)} — Local AI/ML &amp; Dev Storage Audit</h1>
        <div class="subtitle">
          Generated {gen_at} · Scan time {report.duration_ms:.1f} ms · 100% Offline Report (Zero Telemetry)
        </div>
      </div>
      <div style="display:flex;gap:8px;">
        <button id="copySafeCmd" type="button">Copy Safe-Clean Command</button>
        <button id="toggleTheme" type="button">Toggle Light/Dark</button>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="card">
        <div class="kpi-label">True Physical Footprint</div>
        <div class="kpi-val">{total_phys}</div>
        <div class="kpi-sub">Deduplicated by POSIX inode (<code>st_dev, st_ino</code>)</div>
      </div>
      <div class="card">
        <div class="kpi-label">Zero-Risk Safe Reclaimable</div>
        <div class="kpi-val val-safe">{safe_rec}</div>
        <div class="kpi-sub">Orphan blobs, partials, broken links &amp; leftover archives</div>
      </div>
      <div class="card">
        <div class="kpi-label">Max Reclaimable (LRU Eligible)</div>
        <div class="kpi-val val-accent">{total_rec}</div>
        <div class="kpi-sub">Physical blocks actually freed if all unlocked caches pruned</div>
      </div>
      <div class="card">
        <div class="kpi-label">Hardlink-Shared with Live Envs</div>
        <div class="kpi-val val-shared">{shared_hl}</div>
        <div class="kpi-sub">Shared with active Conda/uv envs (0 B freed if unlinked)</div>
      </div>
    </div>

    <div class="section card">
      <h2>Physical Storage Distribution by Ecosystem</h2>
      <div id="distBar" class="bar-track"></div>
      <div id="distLegend" class="legend"></div>
    </div>

    <div class="section">
      <h2>Ecosystem Breakdown</h2>
      <table id="ecoTable">
        <thead>
          <tr>
            <th>Ecosystem</th>
            <th class="num">Items</th>
            <th class="num">Logical Size</th>
            <th class="num">True Physical</th>
            <th class="num">Hardlink-Shared</th>
            <th class="num">Safe Reclaimable</th>
            <th class="num">Total Reclaimable</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>

    <div class="section">
      <h2>Audit Findings &amp; Cross-Ecosystem Duplicates (<span id="findingCount">0</span>)</h2>
      <table id="findingsTable">
        <thead>
          <tr>
            <th>Severity</th>
            <th>Code</th>
            <th>Ecosystem</th>
            <th>Finding &amp; Recommendation</th>
            <th class="num">Reclaimable</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>

    <div class="section">
      <h2>Cache Item Inventory (<span id="itemCount">0</span>)</h2>
      <div class="controls">
        <input id="searchInput" type="search" placeholder="Filter by model name, ecosystem, quantization, or path...">
        <select id="ecoFilter"><option value="">All Ecosystems</option></select>
        <select id="safetyFilter">
          <option value="">All Safety Levels</option>
          <option value="safe">Safe (Orphans / Partials / Archives)</option>
          <option value="cache">Cache (Re-downloadable)</option>
          <option value="caution">Caution (Hardlinked / Locked / Symlink)</option>
        </select>
      </div>
      <table id="itemsTable">
        <thead>
          <tr>
            <th>Ecosystem</th>
            <th>Item / Model</th>
            <th>Kind</th>
            <th>Safety</th>
            <th class="num">Physical</th>
            <th class="num">True Reclaimable</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    const REPORT = {data_json};
    const COLORS = ["#38bdf8", "#22c55e", "#f59e0b", "#a855f7", "#ec4899", "#14b8a6", "#f97316", "#64748b"];

    function fmtBytes(b) {{
      let v = Math.abs(Number(b) || 0);
      const sign = b < 0 ? "-" : "";
      for (const u of ["B", "KB", "MB", "GB", "TB"]) {{
        if (v < 1024 || u === "TB") return u === "B" ? sign + Math.round(v) + " B" : sign + v.toFixed(1) + " " + u;
        v /= 1024;
      }}
      return sign + v.toFixed(1) + " PB";
    }}

    function el(tag, cls, text) {{
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text !== undefined) node.textContent = text;
      return node;
    }}

    // Distribution bar & ecosystem table
    const distBar = document.getElementById("distBar");
    const distLegend = document.getElementById("distLegend");
    const ecoTbody = document.querySelector("#ecoTable tbody");
    const ecoFilter = document.getElementById("ecoFilter");
    const totalPhys = Math.max(1, REPORT.total_physical_bytes || 1);

    REPORT.ecosystems.forEach((eco, idx) => {{
      if (eco.exists) {{
        const opt = el("option", "", eco.display_name + " (" + eco.ecosystem + ")");
        opt.value = eco.ecosystem;
        ecoFilter.appendChild(opt);
      }}
      if (eco.physical_bytes > 0) {{
        const pct = Math.max(0.8, (eco.physical_bytes / totalPhys) * 100);
        const seg = el("div", "bar-seg");
        seg.style.width = pct + "%";
        seg.style.background = COLORS[idx % COLORS.length];
        seg.title = eco.display_name + ": " + fmtBytes(eco.physical_bytes);
        distBar.appendChild(seg);

        const leg = el("span");
        const dot = el("span", "dot");
        dot.style.background = COLORS[idx % COLORS.length];
        leg.appendChild(dot);
        leg.appendChild(document.createTextNode(eco.display_name + " (" + fmtBytes(eco.physical_bytes) + ")"));
        distLegend.appendChild(leg);
      }}

      const tr = el("tr");
      tr.appendChild(el("td", "", eco.display_name + (eco.exists ? "" : " (not present)")));
      tr.appendChild(el("td", "num", String(eco.item_count)));
      tr.appendChild(el("td", "num", fmtBytes(eco.logical_bytes)));
      tr.appendChild(el("td", "num", fmtBytes(eco.physical_bytes)));
      tr.appendChild(el("td", "num", fmtBytes(eco.shared_hardlink_bytes)));
      tr.appendChild(el("td", "num", fmtBytes(eco.safe_reclaimable_bytes)));
      tr.appendChild(el("td", "num", fmtBytes(eco.total_reclaimable_bytes)));
      ecoTbody.appendChild(tr);
    }});

    // Findings table
    const fTbody = document.querySelector("#findingsTable tbody");
    document.getElementById("findingCount").textContent = String(REPORT.findings.length);
    if (REPORT.findings.length === 0) {{
      const tr = el("tr");
      const td = el("td", "", "No orphaned blobs, incomplete downloads, or threshold violations detected.");
      td.colSpan = 5;
      tr.appendChild(td);
      fTbody.appendChild(tr);
    }} else {{
      REPORT.findings.forEach((f) => {{
        const tr = el("tr");
        const tdSev = el("td");
        tdSev.appendChild(el("span", "badge b-" + f.severity, f.severity.toUpperCase()));
        tr.appendChild(tdSev);
        const tdCode = el("td");
        tdCode.appendChild(el("code", "", f.code));
        tr.appendChild(tdCode);
        tr.appendChild(el("td", "", f.ecosystem));
        const tdDesc = el("td");
        tdDesc.appendChild(el("div", "", f.title));
        if (f.recommendation) {{
          const sub = el("div", "subtitle", f.recommendation);
          tdDesc.appendChild(sub);
        }}
        tr.appendChild(tdDesc);
        tr.appendChild(el("td", "num", fmtBytes(f.reclaimable_bytes)));
        fTbody.appendChild(tr);
      }});
    }}

    // Items table with live filtering (capped at 500 rows for instant DOM responsiveness)
    const iTbody = document.querySelector("#itemsTable tbody");
    const searchInput = document.getElementById("searchInput");
    const safetyFilter = document.getElementById("safetyFilter");

    function renderItems() {{
      const q = searchInput.value.trim().toLowerCase();
      const ef = ecoFilter.value;
      const sf = safetyFilter.value;
      iTbody.replaceChildren();
      const matched = REPORT.items.filter((it) => {{
        if (ef && it.ecosystem !== ef) return false;
        if (sf && it.safety !== sf) return false;
        if (q) {{
          const parts = [it.label, it.ecosystem, it.kind, it.quantization || "", it.path, it.notes];
          const hay = parts.join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});
      const suffix = matched.length > 500 ? " (showing top 500)" : "";
      document.getElementById("itemCount").textContent = matched.length + suffix;
      matched.slice(0, 500).forEach((it) => {{
        const tr = el("tr");
        tr.appendChild(el("td", "", it.ecosystem));
        const tdLabel = el("td");
        tdLabel.appendChild(el("div", "", it.label + (it.quantization ? " [" + it.quantization + "]" : "")));
        tdLabel.appendChild(el("div", "subtitle", it.path));
        tr.appendChild(tdLabel);
        tr.appendChild(el("td", "", it.kind));
        const tdSafe = el("td");
        const sBadge = it.active_lock_pids && it.active_lock_pids.length > 0 ? "LOCKED" : it.safety.toUpperCase();
        const sCls = it.active_lock_pids && it.active_lock_pids.length > 0 ? "b-error" : "b-" + it.safety;
        tdSafe.appendChild(el("span", "badge " + sCls, sBadge));
        tr.appendChild(tdSafe);
        tr.appendChild(el("td", "num", fmtBytes(it.physical_bytes)));
        tr.appendChild(el("td", "num", fmtBytes(it.reclaimable_bytes)));
        tr.appendChild(el("td", "", it.notes || ""));
        iTbody.appendChild(tr);
      }});
    }}

    searchInput.addEventListener("input", renderItems);
    ecoFilter.addEventListener("change", renderItems);
    safetyFilter.addEventListener("change", renderItems);
    renderItems();

    document.getElementById("toggleTheme").addEventListener("click", () => {{
      const root = document.documentElement;
      root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
    }});

    document.getElementById("copySafeCmd").addEventListener("click", async (ev) => {{
      const btn = ev.currentTarget;
      const cmd = "weightsweep clean --safe-only --apply";
      try {{
        await navigator.clipboard.writeText(cmd);
        btn.textContent = "Copied: " + cmd;
      }} catch (_e) {{
        btn.textContent = cmd;
      }}
      setTimeout(() => {{ btn.textContent = "Copy Safe-Clean Command"; }}, 2400);
    }});
  </script>
</body>
</html>
"""


def write_html_report(report: ScanReport, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(report), encoding="utf-8")
    return out_path
