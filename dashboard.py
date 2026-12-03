"""
Interactive MLOps Lifecycle & Model Decay Observability Dashboard (`dashboard.py`).

Generates a standalone, zero-dependency HTML5 + SVG + JS dashboard
(`mlops_dashboard.html`) visualizing:
  1. Production Score & Rolling SLA across Concept/Covariate Drift Eras
  2. Decay Alerts, Canary Traffic Splits, Promotions, and Circuit-Breaker Rollbacks
  3. Population Stability Index (PSI) Feature Drift Timeline
  4. Real-Time 60 FPS p99 Inference Latency vs. SLO Guardrail
  5. Versioned Model Registry Lineage & Hyperparameter Audit Table
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List


def generate_mlops_dashboard(
    report: Dict[str, Any],
    output_path: str = "mlops_dashboard.html",
) -> str:
    timeline: List[Dict[str, Any]] = report.get("timeline", [])
    events: List[Dict[str, Any]] = report.get("events", [])
    registry_versions: List[Dict[str, Any]] = report.get("registry_versions", [])
    floor_score = float(report.get("baseline_floor_score", 405.0))
    total_eps = int(report.get("total_live_episodes", len(timeline)))
    downtime_ms = float(report.get("serving_downtime_ms", 0.0))
    final_ver = str(report.get("final_version", "v0"))
    final_model = str(report.get("final_model", "N/A"))
    final_type = str(report.get("final_model_type", "N/A"))
    arch_switches = int(report.get("architecture_switches", 0))
    canary_rollbacks = int(report.get("canary_rollbacks", 0))
    promotions = len(registry_versions)
    live_mean = (
        sum(float(x["score"]) for x in timeline) / len(timeline)
        if timeline
        else floor_score
    )

    data_json = json.dumps(
        {
            "timeline": timeline,
            "events": events,
            "floor_score": floor_score,
        }
    )

    registry_rows_html = []
    for r in reversed(registry_versions):
        status = str(r.get("status", "superseded"))
        badge_cls = (
            "badge-active"
            if status == "active"
            else ("badge-rollback" if status == "rolled_back" else "badge-superseded")
        )
        hp_dict = r.get("hyperparams", {})
        hp_str = ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in hp_dict.items()
        )
        registry_rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(str(r.get('version_id')))}</strong></td>"
            f"<td>{html.escape(str(r.get('parent_version') or 'v0_floor'))}</td>"
            f"<td><code>{html.escape(str(r.get('model_type')))}</code></td>"
            f"<td>{html.escape(str(r.get('era_name')))}</td>"
            f"<td>{float(r.get('benchmark_mean_score', 0.0)):.2f}</td>"
            f"<td>{float(r.get('benchmark_p10_score', 0.0)):.1f}</td>"
            f"<td>+{float(r.get('paired_mean_delta', 0.0)):.1f} (CI&ge;{float(r.get('ci95_low', 0.0)):.1f})</td>"
            f"<td>{float(r.get('p99_latency_ms', 0.0)):.4f} ms</td>"
            f"<td>{float(r.get('shadow_agreement_rate', 0.0)) * 100.0:.1f}%</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(status.upper())}</span></td>"
            f"<td class='hp-cell'>{html.escape(hp_str)}</td>"
            f"</tr>"
        )
    if not registry_rows_html:
        registry_rows_html.append("<tr><td colspan='11'>No promoted versions recorded yet.</td></tr>")

    event_rows_html = []
    for ev in events[-30:]:
        ev_type = str(ev.get("event_type", ""))
        ev_cls = (
            "ev-promo"
            if ev_type == "promotion"
            else ("ev-alert" if ev_type == "decay_alert" else ("ev-era" if ev_type == "era_shift" else "ev-canary"))
        )
        event_rows_html.append(
            f"<div class='event-item {ev_cls}'>"
            f"<span class='ev-ep'>Ep {int(ev.get('episode', 0)):3d}</span>"
            f"<span class='ev-tag'>{html.escape(ev_type.upper())}</span>"
            f"<span class='ev-era-lbl'>[{html.escape(str(ev.get('era', '')))}]</span> "
            f"<span class='ev-detail'>{html.escape(str(ev.get('detail', '')))}</span>"
            f"</div>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>MLE 2026 — Production Model Decay & Redeployment Dashboard</title>
<style>
  :root {{
    --bg: #0b0f19;
    --panel: #131a2a;
    --border: #23304d;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #f43f5e;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 32px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
    padding-bottom: 16px;
    margin-bottom: 22px;
  }}
  h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .kpi-sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 20px;
  }}
  .panel h2 {{ margin: 0 0 12px 0; font-size: 15px; color: #f8fafc; }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
  }}
  svg {{ width: 100%; height: auto; display: block; background: #0e1422; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #0f1626; }}
  .hp-cell {{ color: var(--muted); font-family: Consolas, monospace; font-size: 11.5px; max-width: 320px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-active {{ background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }}
  .badge-superseded {{ background: rgba(148,163,184,0.15); color: #cbd5e1; }}
  .badge-rollback {{ background: rgba(244,63,94,0.2); color: #fb7185; border: 1px solid #f43f5e; }}
  .event-list {{ max-height: 290px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; }}
  .event-item {{ padding: 7px 10px; border-radius: 6px; background: #0e1422; border-left: 3px solid var(--cyan); }}
  .ev-promo {{ border-left-color: var(--green); }}
  .ev-alert {{ border-left-color: var(--amber); }}
  .ev-era {{ border-left-color: var(--purple); }}
  .ev-canary {{ border-left-color: var(--cyan); }}
  .ev-ep {{ font-family: Consolas, monospace; color: var(--muted); margin-right: 8px; }}
  .ev-tag {{ font-weight: 700; margin-right: 8px; }}
  .ev-era-lbl {{ color: #c084fc; margin-right: 6px; font-family: Consolas, monospace; }}
  .legend {{ display: flex; gap: 16px; font-size: 12px; color: var(--muted); margin-bottom: 10px; flex-wrap: wrap; }}
  .leg-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  #tooltip {{
    position: fixed; pointer-events: none; display: none;
    background: rgba(15, 23, 42, 0.96); border: 1px solid #38bdf8;
    padding: 8px 11px; border-radius: 6px; font-size: 12px; color: #f8fafc; z-index: 999;
  }}
</style>
</head>
<body>
<div id="tooltip"></div>
<header>
  <div>
    <h1>Production Model Evolution & Zero-Downtime Redeployment</h1>
    <div class="subtitle">MLOps Observability: Concept Drift Eras &bull; PSI Drift &bull; Paired 95% CI Gate &bull; Shadow &amp; Canary Rollouts</div>
  </div>
  <div class="badge badge-active">Mode: {html.escape(str(report.get("mode", "mlops")))}</div>
</header>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Service Availability</div>
    <div class="kpi-val" style="color: var(--green);">100.0%</div>
    <div class="kpi-sub">Downtime: {downtime_ms:.2f} ms across {total_eps} live eps</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Live Mean Score</div>
    <div class="kpi-val" style="color: var(--cyan);">{live_mean:.1f}</div>
    <div class="kpi-sub">Random Floor: {floor_score:.1f} ({((live_mean - floor_score)/max(1e-6, floor_score))*100:+.1f}%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Active Model Version</div>
    <div class="kpi-val">{html.escape(final_ver)}</div>
    <div class="kpi-sub">{html.escape(final_type)} ({html.escape(final_model)})</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Model Promotions</div>
    <div class="kpi-val" style="color: var(--green);">{promotions}</div>
    <div class="kpi-sub">Architecture Switches: {arch_switches}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Canary / Gate Safety</div>
    <div class="kpi-val" style="color: var(--amber);">{canary_rollbacks}</div>
    <div class="kpi-sub">Automated Canary Circuit-Breaker Rollbacks</div>
  </div>
</div>

<div class="panel">
  <h2>Live Production Score Timeline Across Drift Eras</h2>
  <div class="legend">
    <span><span class="leg-dot" style="background:#38bdf8;"></span>Rolling Mean Score</span>
    <span><span class="leg-dot" style="background:#64748b;"></span>GA Episode Score</span>
    <span><span class="leg-dot" style="background:#facc15;"></span>Canary Traffic Episode</span>
    <span><span class="leg-dot" style="background:#f43f5e;"></span>Random Baseline Floor</span>
    <span><span class="leg-dot" style="background:#10b981;"></span>Version Promotion (GA)</span>
    <span><span class="leg-dot" style="background:#f59e0b;"></span>Decay / Drift Alert</span>
  </div>
  <svg id="scoreChart" viewBox="0 0 1100 320"></svg>
</div>

<div class="two-col">
  <div class="panel">
    <h2>Covariate Feature Drift (PSI)</h2>
    <svg id="psiChart" viewBox="0 0 540 210"></svg>
  </div>
  <div class="panel">
    <h2>Real-Time Inference p99 Latency (60 FPS Budget &le; 0.50 ms)</h2>
    <svg id="latChart" viewBox="0 0 540 210"></svg>
  </div>
</div>

<div class="panel">
  <h2>Versioned Model Registry &amp; Lineage Store</h2>
  <table>
    <thead>
      <tr>
        <th>Ver</th><th>Parent</th><th>Architecture</th><th>Drift Era</th>
        <th>Bench Mean</th><th>p10 Tail</th><th>Paired 95% CI Gain</th>
        <th>p99 Latency</th><th>Shadow Agree</th><th>Status</th><th>Mutated Hyperparameters</th>
      </tr>
    </thead>
    <tbody>
      {"".join(registry_rows_html)}
    </tbody>
  </table>
</div>

<div class="panel">
  <h2>MLOps Lifecycle Event Audit Log</h2>
  <div class="event-list">
    {"".join(event_rows_html)}
  </div>
</div>

<script>
const DATA = {data_json};
const tl = DATA.timeline || [];
const evs = DATA.events || [];
const tip = document.getElementById('tooltip');

function showTip(evt, htmlText) {{
  tip.innerHTML = htmlText;
  tip.style.display = 'block';
  tip.style.left = (evt.clientX + 12) + 'px';
  tip.style.top = (evt.clientY + 12) + 'px';
}}
function hideTip() {{ tip.style.display = 'none'; }}

function renderScoreChart() {{
  const svg = document.getElementById('scoreChart');
  if (!tl.length) return;
  const W = 1100, H = 320, padL = 55, padR = 25, padT = 28, padB = 34;
  const maxEp = Math.max(...tl.map(d => d.episode), 1);
  const maxSc = Math.max(...tl.map(d => Math.max(d.score, d.rolling_mean)), DATA.floor_score * 2, 1200) * 1.08;
  const x = ep => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * (W - padL - padR);
  const y = sc => H - padB - (Math.min(maxSc, Math.max(0, sc)) / maxSc) * (H - padT - padB);

  let out = '';
  // Shaded Era bands
  const eraColors = ['#131c31', '#1a1830', '#14242b', '#261924', '#162033'];
  let startIdx = 0, bandIdx = 0;
  for (let i = 1; i <= tl.length; i++) {{
    if (i === tl.length || tl[i].era !== tl[startIdx].era) {{
      const x1 = x(tl[startIdx].episode);
      const x2 = x(tl[i - 1].episode);
      const col = eraColors[bandIdx % eraColors.length];
      out += `<rect x="${{x1}}" y="${{padT}}" width="${{Math.max(2, x2 - x1)}}" height="${{H - padT - padB}}" fill="${{col}}" />`;
      out += `<text x="${{x1 + 6}}" y="${{padT + 14}}" fill="#94a3b8" font-size="10.5" font-family="Consolas">${{tl[startIdx].era}}</text>`;
      startIdx = i;
      bandIdx++;
    }}
  }}

  // Grid & Y-axis labels
  for (let g = 0; g <= 4; g++) {{
    const val = (maxSc / 4) * g;
    const yg = y(val);
    out += `<line x1="${{padL}}" y1="${{yg}}" x2="${{W - padR}}" y2="${{yg}}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${{padL - 8}}" y="${{yg + 4}}" fill="#64748b" font-size="10.5" text-anchor="end">${{Math.round(val)}}</text>`;
  }}

  // Baseline floor line
  const yFloor = y(DATA.floor_score);
  out += `<line x1="${{padL}}" y1="${{yFloor}}" x2="${{W - padR}}" y2="${{yFloor}}" stroke="#f43f5e" stroke-dasharray="5,4" stroke-width="1.5"/>`;

  // Event vertical markers
  evs.forEach(ev => {{
    const xe = x(ev.episode);
    if (ev.event_type === 'promotion') {{
      out += `<line x1="${{xe}}" y1="${{padT}}" x2="${{xe}}" y2="${{H - padB}}" stroke="#10b981" stroke-width="1.6" stroke-dasharray="3,3"/>`;
      out += `<text x="${{xe + 3}}" y="${{H - padB - 6}}" fill="#34d399" font-size="10" font-weight="bold">${{ev.version || 'GA'}}</text>`;
    }} else if (ev.event_type === 'decay_alert') {{
      out += `<line x1="${{xe}}" y1="${{padT}}" x2="${{xe}}" y2="${{H - padB}}" stroke="#f59e0b" stroke-width="1.1" stroke-opacity="0.65"/>`;
    }}
  }});

  // Scatter episode points
  tl.forEach((d, idx) => {{
    const cx = x(d.episode), cy = y(d.score);
    const col = d.is_canary ? '#facc15' : '#64748b';
    out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{d.is_canary ? 3.6 : 2.6}}" fill="${{col}}" data-idx="${{idx}}" class="ep-dot"/>`;
  }});

  // Rolling mean polyline
  const pts = tl.map(d => `${{x(d.episode).toFixed(1)}},${{y(d.rolling_mean).toFixed(1)}}`).join(' ');
  out += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${{pts}}"/>`;

  svg.innerHTML = out;
  svg.querySelectorAll('.ep-dot').forEach(el => {{
    el.addEventListener('mouseenter', evt => {{
      const d = tl[+el.getAttribute('data-idx')];
      showTip(evt, `<strong>Ep ${{d.episode}}</strong> [${{d.era}}]<br/>Model: ${{d.model_name}} (${{d.version}})<br/>Score: ${{d.score}} | Rolling: ${{d.rolling_mean}}<br/>PSI: ${{d.psi}} | p99: ${{d.p99_latency_ms}} ms`);
    }});
    el.addEventListener('mouseleave', hideTip);
  }});
}}

function renderLineMetric(svgId, field, threshold, color, threshLabel) {{
  const svg = document.getElementById(svgId);
  if (!tl.length) return;
  const W = 540, H = 210, padL = 48, padR = 18, padT = 18, padB = 26;
  const maxEp = Math.max(...tl.map(d => d.episode), 1);
  const maxVal = Math.max(...tl.map(d => d[field] || 0), threshold * 1.35, 0.05);
  const x = ep => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * (W - padL - padR);
  const y = v => H - padB - (Math.min(maxVal, Math.max(0, v)) / maxVal) * (H - padT - padB);

  let out = '';
  for (let g = 0; g <= 3; g++) {{
    const val = (maxVal / 3) * g;
    const yg = y(val);
    out += `<line x1="${{padL}}" y1="${{yg}}" x2="${{W - padR}}" y2="${{yg}}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${{padL - 6}}" y="${{yg + 4}}" fill="#64748b" font-size="10" text-anchor="end">${{val.toFixed(3)}}</text>`;
  }}
  const yt = y(threshold);
  out += `<line x1="${{padL}}" y1="${{yt}}" x2="${{W - padR}}" y2="${{yt}}" stroke="#f43f5e" stroke-dasharray="4,4" stroke-width="1.4"/>`;
  out += `<text x="${{W - padR - 4}}" y="${{yt - 5}}" fill="#fb7185" font-size="10" text-anchor="end">${{threshLabel}}</text>`;

  const pts = tl.map(d => `${{x(d.episode).toFixed(1)}},${{y(d[field] || 0).toFixed(1)}}`).join(' ');
  out += `<polyline fill="none" stroke="${{color}}" stroke-width="2" points="${{pts}}"/>`;
  svg.innerHTML = out;
}}

renderScoreChart();
renderLineMetric('psiChart', 'psi', 0.26, '#a855f7', 'Drift Alert PSI=0.26');
renderLineMetric('latChart', 'p99_latency_ms', 0.50, '#10b981', 'SLO <= 0.50 ms');
</script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return output_path
