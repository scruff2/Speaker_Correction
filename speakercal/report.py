"""The guided session's before-and-after report: one HTML file that needs nothing else, made from the session's results."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from .correct import log_grid
from . import room_map
from .guided import FAIL, N_SPOTS, NOTE, PASS, SIDES, WARN, Session, _floats

MARKS = {PASS: "&#10003; pass", WARN: "! note this", FAIL: "&#10007; failed", NOTE: "&ndash;", "skipped": "skipped", "old": "out of date", "": "not done"}
W, H, L, R, T, B = 860, 300, 52, 16, 12, 40  # of a chart and its margins, px

CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--band:#f4f6f8;--s1:#257de0;--s2:#f47230;--thin:#b9bec4;--good:#0a7d1c;--warn:#8a5a00;--bad:#c22b2c}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--band:#212427;--s1:#338ced;--s2:#e76624;--thin:#555b61;--good:#4cc25f;--warn:#fbb315;--bad:#ef6b6c}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,"Segoe UI",sans-serif;margin:0 auto;max-width:900px;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 6px}h3{font-size:15px;margin:22px 0 2px}p{margin:6px 0 10px;max-width:70ch;overflow-wrap:anywhere}
.sub{color:var(--ink2)}table{border-collapse:collapse;margin:10px 0;font-size:14px}th,td{padding:5px 14px 5px 0;text-align:right;border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums}td.n{white-space:nowrap}
th{color:var(--ink2);font-weight:500}th:first-child,td:first-child{text-align:left}td.w{text-align:left}
.key{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:4px 0}.key i{display:inline-block;width:20px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}
.chart{position:relative;overflow-x:auto}svg{display:block;width:100%;min-width:560px;height:auto}svg text{fill:var(--ink2);font-size:12px}
.tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:6px 10px;font-size:13px;display:none;white-space:nowrap;box-shadow:0 2px 8px #0003}
.tip b{font-variant-numeric:tabular-nums}.pass{color:var(--good)}.warn,.old{color:var(--warn)}.fail{color:var(--bad)}.note,.skipped{color:var(--ink2)}
.sim{border:2px solid var(--warn);border-radius:8px;padding:8px 14px;margin:14px 0}.map{max-width:640px}ul{padding-left:20px}details{margin:6px 0 10px}summary{cursor:pointer;color:var(--ink2)}
"""

JS = """
for(const box of document.querySelectorAll('.chart')){const d=JSON.parse(box.dataset.c),svg=box.querySelector('svg'),tip=box.querySelector('.tip'),hair=svg.querySelector('.hair');
svg.addEventListener('pointermove',e=>{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)*d.w/r.width,t=(px-d.l)/(d.w-d.l-d.r);if(t<0||t>1){leave();return}
const f=d.lo*Math.pow(d.hi/d.lo,t);let k=0;for(let i=1;i<d.f.length;i++)if(Math.abs(Math.log(d.f[i]/f))<Math.abs(Math.log(d.f[k]/f)))k=i;
const x=d.l+(d.w-d.l-d.r)*Math.log(d.f[k]/d.lo)/Math.log(d.hi/d.lo);hair.setAttribute('x1',x);hair.setAttribute('x2',x);hair.style.display='';
tip.replaceChildren();const h=document.createElement('div');h.textContent=(d.f[k]<1000?d.f[k].toFixed(0)+' Hz':(d.f[k]/1000).toFixed(2)+' kHz');tip.append(h);
for(const s of d.s){const v=s.y[k];if(v===null)continue;const p=document.createElement('div'),i=document.createElement('i'),b=document.createElement('b');i.style.cssText='display:inline-block;width:14px;border-top:3px solid var('+s.c+');vertical-align:middle;margin-right:6px';b.textContent=v.toFixed(d.n)+' '+d.u+' ';p.append(i,b,s.name);tip.append(p)}
tip.style.display='block';const left=x*r.width/d.w;tip.style.left=(left>r.width/2?left-tip.offsetWidth-12:left+12)+'px';tip.style.top='16px'});
function leave(){tip.style.display='none';hair.style.display='none'}svg.addEventListener('pointerleave',leave)}
"""


def _chart(f, series, y_lo: float, y_hi: float, step: float, unit: str, what: str, lo: float, hi: float, band=None, thin=(), digits: int = 1) -> str:
    """Curves against frequency. `series`: (name, colour variable, values); `thin`: values drawn grey behind them."""
    f = np.asarray(f, dtype=np.float64)
    keep = np.nonzero((f >= lo) & (f <= hi))[0]
    keep = keep[:: max(1, len(keep) // 360)]

    def x(v):
        return L + (W - L - R) * np.log(np.asarray(v, dtype=np.float64) / lo) / np.log(hi / lo)

    def y(v):
        return T + (H - T - B) * (y_hi - np.clip(v, y_lo, y_hi)) / (y_hi - y_lo)

    def line(values, style):
        runs, now = [], []
        for a, b in zip(x(f[keep]), values[keep]):
            if np.isfinite(b):
                now.append(f"{a:.1f},{y(b):.1f}")
            elif now:
                runs, now = [*runs, now], []
        return "".join(f'<polyline fill="none" stroke-linejoin="round" {style} points="{" ".join(r)}"/>' for r in [*runs, now] if len(r) > 1)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(what)}">']
    if band:
        a, b = float(x(max(band[0], lo))), float(x(min(band[1], hi)))
        out.append(f'<rect x="{a:.1f}" y="{T}" width="{b - a:.1f}" height="{H - T - B}" fill="var(--band)"/>')
    for v in np.arange(y_lo, y_hi + 1e-9, step):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for v in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        if lo <= v <= hi:
            out.append(f'<text x="{float(x(v)):.1f}" y="{H - B + 18}" text-anchor="middle">{v if v < 1000 else f"{v // 1000}k"}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle">frequency (Hz)</text>'
               f'<text transform="translate(13 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle">{html.escape(what)}</text>')
    out += [line(_floats(v), 'stroke="var(--thin)" stroke-width="1"') for v in thin]
    out += [line(_floats(v), f'stroke="var({c})" stroke-width="2"') for _, c, v in series]
    out.append(f'<line class="hair" y1="{T}" y2="{H - B}" stroke="var(--ink2)" style="display:none"/></svg>')

    def nums(v):
        return [None if not np.isfinite(a) else round(float(a), 3) for a in _floats(v)[keep]]

    data = {"w": W, "l": L, "r": R, "lo": lo, "hi": hi, "n": digits, "u": unit, "f": [round(float(v), 2) for v in f[keep]],
            "s": [{"name": n, "c": c, "y": nums(v)} for n, c, v in series]}
    key = "".join(f'<span><i style="border-color:var({c})"></i>{html.escape(n)}</span>' for n, c, _ in series) if len(series) > 1 else ""
    if len(thin):
        key += '<span><i style="border-color:var(--thin);border-top-width:1px"></i>each place</span>'
    return f'<div class="key">{key}</div><div class="chart" data-c="{html.escape(json.dumps(data))}">{"".join(out)}<div class="tip"></div></div>'


def _table(head, rows) -> str:
    def cell(v):
        return "&ndash;" if v is None else html.escape(v) if isinstance(v, str) else f"{v:.1f}"

    return ("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td{' class=n' if k and len(cell(v)) < 20 else ''}>{cell(v)}</td>" for k, v in enumerate(r)) + "</tr>" for r in rows) + "</table>")


def _at(curve, hz) -> float | None:
    v = float(np.interp(np.log(hz), np.log(log_grid()), _floats(curve)))
    return v if np.isfinite(v) else None


def page(title: str, parts: list[str]) -> str:
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}<script>{JS}</script></body></html>")


def summary_rows(s: Session) -> list[tuple]:
    """What the session changed: (what, before, after, unit). The figures at the top of the report."""
    out = []
    v = s.data("verify")
    for side in SIDES:
        if side in v:
            out.append((f"{side} speaker: unevenness at the seat, dB rms", v[side]["before"], v[side]["after"]))
    for side in SIDES:
        d = s.data(f"close_{side.lower()}")
        if d.get("total_after") is not None:
            out.append((f"{side} speaker: distortion at {d['levels'][-1]:.0f} dBFS, dB relative to the tones", d["total_before"], d["total_after"]))
    return out


def decay_at_seat(s: Session, places=None) -> tuple[np.ndarray, np.ndarray]:
    """T20 by band, the median over the places (all of them if not given) and both speakers."""
    got = [s.data(k)[side] for k in places or s.spots() for side in SIDES]
    if not got:
        return np.zeros(0), np.zeros(0)
    t = np.array([_floats(g["t20"]) for g in got])
    seen = np.any(np.isfinite(t), axis=0)
    mid = np.full(t.shape[1], np.nan)
    mid[seen] = np.nanmedian(t[:, seen], axis=0)
    return _floats(got[0]["t_f"]), mid


def build(s: Session) -> str:
    st, out = s.settings, []
    out.append(f"<h1>Speakers, before and after</h1><p class='sub'>Guided session of {html.escape(s.created)}"
               + (f", {html.escape(str(s.equipment.get('out', '')))}" if s.equipment.get("out") else "") + "</p>")
    if s.simulated:
        out.append("<p class='sim'><b>Simulated.</b> These figures come from a simulated room and simulated speakers, not from yours.</p>")
    rows = summary_rows(s)
    if rows:
        out.append(_table(("Measured", "before", "after"), rows))
        out.append("<p class='sub'>Lower is better in every row. &ldquo;After&rdquo; is a second measurement with the correction playing, not a prediction.</p>")
    else:
        out.append("<p>No before-and-after figures yet: the Before and after step has not been done.</p>")

    ver, cor = s.data("verify"), s.data("correct")
    if cor or ver:
        out.append("<h2>Tone at the seat</h2>")
        out.append(f"<p>The response with the room, smoothed over 1/6 octave. The correction acts in the shaded band, {st.band[0]:.0f} to {st.band[1]:.0f} Hz; "
                   f"the target is {html.escape(st.target.title)}.</p>")
    for side in SIDES:
        if side in ver:
            d = ver[side]
            out.append(f"<h3>{side} speaker, measured plain and then corrected, the microphone in one place</h3>")
            out.append(_chart(log_grid(), [("before", "--s2", d["plain"]), ("after", "--s1", d["corrected"])], -20, 15, 5, "dB", "level (dB)", 30, 18000, st.band))
            hz = (63, 125, 250, 500, 1000, 2000, 4000, 8000)
            out.append("<details><summary>As a table</summary>" + _table(("Hz", *map(str, hz)), [
                ("before", *(_at(d["plain"], v) for v in hz)), ("after", *(_at(d["corrected"], v) for v in hz))]) + "</details>")
        if side in cor:
            d = cor[side]
            out.append(f"<h3>{side} speaker, what the correction was made from</h3>")
            out.append(_chart(log_grid(), [("average of the places", "--s2", d["average"]), ("correction gain", "--s1", d["gain"])], -20, 15, 5, "dB", "level (dB)", 30, 18000,
                              st.band, thin=[s.data(k)[side]["curve"] for k in s.spots()]))
            out.append(f"<p class='sub'>Unevenness {d['before']:.1f} dB rms as it is; {d['fair']:.1f} dB expected where it was not measured. "
                       f"Saved as {html.escape(d['file'])}.</p>")

    close = {side: s.data(f"close_{side.lower()}") for side in SIDES}
    if any(close.values()):
        out.append("<h2>Distortion, close to the speaker</h2><p>Each harmonic relative to the tone that made it. Lower is better.</p>")
    for side, d in close.items():
        if not d:
            continue
        loud = d["levels"][-1]
        for n, name in (("2", "2nd harmonic"), ("3", "3rd harmonic")):
            series = [("as it is", "--s2", d["hd"][n][-1])] + ([("corrected", "--s1", d["after"][n])] if d["after"] else [])
            out.append(f"<h3>{side} speaker, {name} at {loud:.0f} dBFS</h3>" + _chart(d["f"], series, -80, 0, 20, "dB", "relative to the tone (dB)", 33, 1100, thin=()))
        about = "" if d["spl_measured"] else "about "
        if any(v is not None for v in d["spl"]):
            out.append("<p class='sub'>Loudness at the microphone, 60 to 200 Hz: " + ", ".join(
                f"{about}{v:.0f} dB SPL at {lv:.0f} dBFS" for v, lv in zip(d["spl"], d["levels"]) if v is not None) + ".</p>")
        if d["rows"]:
            out.append(f"<details><summary>{side} speaker, all figures</summary>" + _table((f"dB relative to the tones, {loud:.0f} dBFS", "before", "after"), d["rows"]) + "</details>")

    w = s.data("walls")
    if w.get("surfaces"):
        out.append("<h2>Where the reflections come from</h2><p>Worked out from when each reflection arrives at the places around the seat. Levels are against the "
                   "direct sound. A solid wall is one that both speakers put at the same distance; a dashed one with a question mark is not confirmed. "
                   "Green marks where a panel 60 cm wide would meet the reflection.</p>")
        out.append(f"<div class='map'>{room_map.draw(w, room_map.PAGE)}</div>")
        rows = [(v["name"][0].upper() + v["name"][1:] + ("" if v["agreed"] else " (not confirmed)"), f"{v['distance']:.2f}", side, f"{r['level_db']:.0f}", f"{r['delay_ms']:.1f}",
                 room_map.where(v, side, w["room"])) for v in w["surfaces"] for side, r in v["sides"].items()]
        out.append(_table(("Surface", "m from the seat", "speaker", "dB", "ms late", "middle of the panel"), rows))
        out.append("<p class='sub'>Check the distances with a tape: where one is right, so is the reflection. A thin panel acts on the middle and treble only, not on the bass.</p>")

    f, t = decay_at_seat(s)
    if np.any(np.isfinite(t)):
        mid = t[(f >= 200) & (f <= 4000)]
        mid = mid[np.isfinite(mid)]
        i = int(np.nanargmax(t))
        out.append("<h2>The room</h2><p>How long the sound takes to die away (T20, the time for 60 dB). No correction changes this; absorbing panels do. "
                   + (f"From 200 Hz to 4 kHz it is {np.median(mid):.2f} s. " if len(mid) else "") + f"The slowest band is {f[i]:.0f} Hz, {t[i]:.2f} s.</p>")
        top = max(0.8, float(np.ceil(np.nanmax(t) * 5 + 0.5) / 5))
        out.append(_chart(f, [("decay time, middle of all places", "--s1", t)], 0, top, 0.2, "s", "decay time (s)", 30, 14000, digits=2))
        ok = np.isfinite(t)
        out.append("<details><summary>As a table</summary>" + _table(("Hz", "T20, s"), [(f"{a:.0f}", f"{b:.2f}") for a, b in zip(f[ok], t[ok])]) + "</details>")

    out.append("<h2>Every step</h2><table><tr><th>Step</th><th style='text-align:left'>Result</th><th style='text-align:left'>What was found</th></tr>")
    for step in s.steps:
        r, status = s.results.get(step.key, {}), s.status(step.key)
        found = "<br>".join(f"<span class='{k}'>{'! ' if k == WARN else ''}{html.escape(text)}</span>" for k, text in r.get("lines", []))
        out.append(f"<tr><td>{html.escape(step.title)}</td><td class='w {status}'>{MARKS[status]}</td><td class='w'>{found}</td></tr>")
    out.append("</table>")
    if len(s.spots()) < N_SPOTS and cor:
        out.append(f"<p class='sub'>The corrections rest on {len(s.spots())} of {N_SPOTS} places.</p>")
    sw = st.sweep
    out.append(f"<p class='sub'>Sweeps: {sw.dur:.0f} s at {sw.level_dbfs:.0f} dBFS, largest boost {st.max_boost_db:.0f} dB. "
               f"Settings and results are in {html.escape(str(s.file))}.</p>")
    return page("Speakers, before and after", out)


def write(s: Session) -> Path:
    path = s.folder / "report.html"
    path.write_text(build(s), encoding="utf-8")
    return path
