#!/usr/bin/env python3
"""Shared chrome for the interactive viewers.

Plotly's own page furniture -- its title, legend, modebar and updatemenus --
is framework default, and it reads that way: a plot floating in the middle of
a black page with most of the viewport unused. This module replaces all of it
with one layout the demos share.

The arrangement follows what the tools in this space actually do. Foxglove
pushes layer and settings controls into a narrow sidebar so the 3D view keeps
the real estate; Rerun's viewer panels are square-cornered, tightly padded,
title bar over content, with a near-black canvas and a colour accent reserved
for interactive state. The colour tokens below are Rerun's structure --
canvas / surface / elevated, and a three-step ink ramp -- adapted so that
chrome stays monochrome and hue belongs to the data alone. That last rule is
why the camera palette reads at a glance: nothing else on the page competes
with it.

Numbers are set in a monospace face with tabular figures so a readout does not
reflow as its value changes.
"""

from __future__ import annotations

import json

# Rerun-derived tokens. Chrome is monochrome by design -- the only hues on the
# page belong to the data, so the camera colours never compete with the UI.
CSS = """
:root {
  --canvas:#000; --surface:#0a0a0a; --panel:#121212;
  --line:#1e1e1e; --line-hi:#3a3a3a;
  --ink:#f5f5f5; --ink-2:#a1a1a1; --ink-3:#5c5c5c;
  --ui: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
}
* { box-sizing:border-box; margin:0; padding:0; }
html, body { height:100%; }
body {
  background:var(--canvas); color:var(--ink);
  font-family:var(--ui); font-size:13px; line-height:1.45;
  display:grid; grid-template-rows:auto 1fr auto;
  grid-template-columns:232px 1fr; overflow:hidden;
}

/* ---- header ------------------------------------------------------ */
header {
  grid-column:1 / -1; display:flex; align-items:stretch;
  border-bottom:1px solid var(--line); background:var(--surface);
}
.ident { padding:10px 16px; border-right:1px solid var(--line); min-width:232px; }
.ident .kicker {
  font-size:10px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--ink-3);
}
.ident .name { font-family:var(--mono); font-size:13px; color:var(--ink); margin-top:2px; }
.stats { display:flex; }
.stat { padding:10px 18px; border-right:1px solid var(--line); }
.stat .k {
  font-size:10px; letter-spacing:.12em; text-transform:uppercase; color:var(--ink-3);
}
.stat .v {
  font-family:var(--mono); font-size:13px; color:var(--ink);
  font-variant-numeric:tabular-nums; margin-top:2px;
}
.stat .v.warn { color:#e0a33e; }

/* ---- sidebar ----------------------------------------------------- */
aside {
  background:var(--surface); border-right:1px solid var(--line);
  overflow-y:auto; display:flex; flex-direction:column;
}
.group { border-bottom:1px solid var(--line); padding:12px 0 14px; }
.group > h2 {
  font-size:10px; font-weight:600; letter-spacing:.14em; text-transform:uppercase;
  color:var(--ink-3); padding:0 16px 8px;
}
.views { display:flex; flex-direction:column; gap:1px; padding:0 10px; }
.views button {
  font-family:var(--ui); font-size:12px; text-align:left; color:var(--ink-2);
  background:transparent; border:1px solid transparent; border-radius:0;
  padding:5px 8px; cursor:pointer;
}
.views button:hover { color:var(--ink); background:var(--panel); }
.views button[aria-pressed="true"] {
  color:var(--ink); background:var(--panel); border-color:var(--line-hi);
}

.layers { display:flex; flex-direction:column; padding:0 10px; gap:1px; }
.layer {
  display:flex; align-items:center; gap:9px; padding:5px 8px;
  cursor:pointer; border:1px solid transparent; user-select:none;
}
.layer:hover { background:var(--panel); }
.layer .sw {
  width:9px; height:9px; flex:0 0 9px; border:1px solid rgba(255,255,255,.25);
}
.layer .lb { flex:1; font-size:12px; color:var(--ink-2); min-width:0;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.layer .ct {
  font-family:var(--mono); font-size:11px; color:var(--ink-3);
  font-variant-numeric:tabular-nums;
}
.layer[data-on="1"] .lb { color:var(--ink); }
.layer[data-on="0"] .sw { background:transparent !important; opacity:.35; }
.layer[data-on="0"] .lb { color:var(--ink-3); text-decoration:line-through; }

.readout { padding:0 16px; display:grid; grid-template-columns:1fr auto; gap:3px 10px; }
.readout dt { font-size:11px; color:var(--ink-3); }
.readout dd {
  font-family:var(--mono); font-size:11px; color:var(--ink-2);
  font-variant-numeric:tabular-nums; text-align:right;
}

/* ---- viewport ---------------------------------------------------- */
main { position:relative; background:var(--canvas); overflow:hidden; }
#viewport, #viewport .plot-container, #viewport .svg-container { width:100% !important; height:100% !important; }
.modebar { display:none !important; }

.hint {
  position:absolute; left:14px; bottom:12px; font-size:11px; color:var(--ink-3);
  pointer-events:none;
}

/* ---- footer ------------------------------------------------------ */
footer {
  grid-column:1 / -1; border-top:1px solid var(--line); background:var(--surface);
  padding:7px 16px; font-size:11px; color:var(--ink-3);
  display:flex; gap:20px; flex-wrap:wrap;
}
footer b { font-weight:600; color:var(--ink-2); }

@media (max-width:760px) {
  body { grid-template-columns:1fr; grid-template-rows:auto auto 1fr auto; }
  aside { max-height:34vh; border-right:0; border-bottom:1px solid var(--line); }
  .ident { min-width:0; }
}
"""

JS = """
const GD = document.getElementById('viewport');

/* View presets. Plotly's updatemenus are replaced by these so the active
   state is legible -- the default active button rendered near-invisible. */
document.querySelectorAll('.views button').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('.views button')
      .forEach(o => o.setAttribute('aria-pressed', String(o === b)));
    Plotly.relayout(GD, {'scene.camera': VIEWS[b.dataset.view]});
  });
});

/* Layer toggles stand in for the legend, which is hidden. Each row owns a
   list of trace indices so a group of traces (mesh, edges, hover points)
   switches as one thing. */
document.querySelectorAll('.layer').forEach(row => {
  row.addEventListener('click', () => {
    const on = row.dataset.on === '1' ? 0 : 1;
    row.dataset.on = String(on);
    Plotly.restyle(GD, {visible: on ? true : 'legendonly'},
                   JSON.parse(row.dataset.traces));
  });
});

const fit = () => Plotly.Plots.resize(GD);
window.addEventListener('resize', fit);
setTimeout(fit, 0);
"""


def _stat(k: str, v: str, warn: bool = False) -> str:
    cls = " warn" if warn else ""
    return f'<div class="stat"><div class="k">{k}</div><div class="v{cls}">{v}</div></div>'


def build_page(*, title: str, kicker: str, name: str, stats: list,
               views: dict, layers: list, readout: list,
               footnotes: list, plot_html: str) -> str:
    """Assemble the shell around a Plotly div.

    stats     -- (label, value, warn) tuples for the header strip
    views     -- {label: plotly camera dict}, first one is the opening view
    layers    -- (label, colour, count, trace_indices, on) tuples
    readout   -- (term, value) pairs for the sidebar readout
    footnotes -- strings; caveats that belong on the page, not in a tooltip
    """
    view_btns = "".join(
        f'<button data-view="{k}" aria-pressed="{str(i == 0).lower()}">{k}</button>'
        for i, k in enumerate(views)
    )
    layer_rows = "".join(
        f'<div class="layer" data-on="{1 if on else 0}" '
        f'data-traces=\'{json.dumps(idx)}\'>'
        f'<span class="sw" style="background:{colour}"></span>'
        f'<span class="lb">{label}</span>'
        f'<span class="ct">{count}</span></div>'
        for label, colour, count, idx, on in layers
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}</style></head><body>

<header>
  <div class="ident"><div class="kicker">{kicker}</div><div class="name">{name}</div></div>
  <div class="stats">{"".join(_stat(*s) for s in stats)}</div>
</header>

<aside>
  <div class="group"><h2>View</h2><div class="views">{view_btns}</div></div>
  <div class="group"><h2>Layers</h2><div class="layers">{layer_rows}</div></div>
  <div class="group" style="border-bottom:0"><h2>Scene</h2>
    <dl class="readout">{"".join(f"<dt>{t}</dt><dd>{v}</dd>" for t, v in readout)}</dl>
  </div>
</aside>

<main>{plot_html}<div class="hint">drag to orbit · scroll to zoom</div></main>

<footer>{"".join(f"<span>{n}</span>" for n in footnotes)}</footer>

<script>const VIEWS = {json.dumps(views)};</script>
<script>{JS}</script>
</body></html>
"""
