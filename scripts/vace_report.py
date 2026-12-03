"""Build a comparison page for one VACE run folder: cropped preview videos + the scores from vace_score.py.

  python scripts/vace_report.py work/vace/runs/s1 [--out work/vace/report_s1] [--notes notes.html]
Run vace_score.py on the folder first. Writes <out>/index.html and <out>/media/*.mp4 (bench area, 840x580 native pixels,
small enough to publish all clips together). The baseline is the request with the most common value of every
setting; every other clip is labelled by what differs from it.
"""
import argparse
import html
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sg_paths import ROOT  # noqa: E402

CROP = "crop=840:580:360:30"   # bench area of the 1280x720 view, native resolution
KEYS = ["beat", "mask", "guidance", "cond", "steps", "shift", "seed", "refs"]
LABEL = dict(mask="mask", guidance="guidance", cond="VACE scale", steps="steps", shift="shift", seed="seed",
             refs="references")
# (column, title, better, format)
COLS = [("pck", "pose match", "high", "{:.2f}"), ("swap", "id swap", "low", "{:.0%}"),
        ("dE_woman", "ΔE her", "low", "{:.0f}"), ("dE_man", "ΔE him", "low", "{:.0f}"),
        ("col_std_woman", "drift her", "low", "{:.1f}"), ("col_std_man", "drift him", "low", "{:.1f}"),
        ("flicker", "flicker", "low", "{:.2f}"), ("seam", "seam", "low", "{:.1f}"), ("bg_err", "bg error", "low", "{:.1f}")]


def encode(src, dst, vf=CROP):
    if os.path.exists(dst) and os.path.getmtime(dst) > os.path.getmtime(src):
        return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", vf, "-c:v", "libx264", "-crf", "23",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", dst], check=True)


def control_video(npz, dst):
    """Driving input (plate outside the mask, skeleton inside) as a preview mp4."""
    if os.path.exists(dst) and os.path.getmtime(dst) > os.path.getmtime(npz):
        return
    c = np.load(npz)["control"]
    T, H, W = c.shape[:3]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", "16", "-i", "-", "-vf", CROP, "-c:v", "libx264", "-crf", "23", "-preset", "slow",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(c).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def settings(row, req):
    inp = os.path.basename(req["inputs"])[:-4]
    g = lambda v: "%g" % v  # noqa: E731
    m = inp.split("_")[-1]
    m = f"+{m[3:]} px" if m.startswith("sil") else m
    return dict(beat=row["beat"], mask=m, guidance=g(row["guidance"]), cond=g(row["cond"]), steps=row["steps"],
                shift=g(row["shift"]), seed=row["seed"], refs=row["refs"], inputs=inp)


def fmt(col, v):
    if v is None:
        return "–"
    f = next(c[3] for c in COLS if c[0] == col)
    return f.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--notes", default=None, help="HTML fragment with findings, placed above the clips")
    ap.add_argument("--title", default="VACE Stage-1 Sweep")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    out = os.path.abspath(a.out or os.path.join(ROOT, "work", "vace", "report_" + os.path.basename(run)))
    media = os.path.join(out, "media")
    os.makedirs(media, exist_ok=True)
    rows = json.load(open(os.path.join(run, "scores.json")))
    for r in rows:
        req = json.load(open(os.path.join(run, r["name"] + ".json")))
        r["set"] = settings(r, req)
        r["prompt"] = req["prompt"]
        encode(os.path.join(run, r["name"] + ".mp4"), os.path.join(media, r["name"] + ".mp4"))
        npz = req["inputs"]
        r["ctrl"] = r["set"]["inputs"] + "_control.mp4"
        control_video(npz, os.path.join(media, r["ctrl"]))
    base = {k: Counter(str(r["set"][k]) for r in rows).most_common(1)[0][0] for k in KEYS if k != "beat"}
    for r in rows:
        r["diff"] = [f"{LABEL[k]} {r['set'][k]}" for k in KEYS if k != "beat" and str(r["set"][k]) != base[k]]
        if r["set"]["refs"] == 0:
            r["diff"] = [d if not d.startswith("references") else "no reference images" for d in r["diff"]]
    # best value per column within each beat
    best = {}
    for beat in {r["beat"] for r in rows}:
        rs = [r for r in rows if r["beat"] == beat]
        for col, _, better, _ in COLS:
            v = [r[col] for r in rs if r.get(col) is not None]
            if len(v) > 1:
                best[(beat, col)] = max(v) if better == "high" else min(v)

    def cell(r, col):
        b = best.get((r["beat"], col))
        cls = ' class="best"' if b is not None and r.get(col) == b else ""
        return f"<td{cls}>{fmt(col, r.get(col))}</td>"

    def card(r, cap):
        chips = "".join(f'<span class="chip">{html.escape(d)}</span>' for d in r["diff"]) or '<span class="chip base">baseline</span>'
        stats = " · ".join(f"{t} {fmt(c, r.get(c))}" for c, t, _, _ in COLS[:2] + [COLS[6]])
        return (f'<figure class="card"><video src="media/{r["name"]}.mp4" autoplay muted loop playsinline '
                f'preload="auto"></video><figcaption><div class="cap">{cap}</div><div class="chips">{chips}</div>'
                f'<div class="stats">{stats}</div></figcaption></figure>')

    beats = sorted({r["beat"] for r in rows})
    is_base = lambda r: not r["diff"]  # noqa: E731
    sec = []
    # 1. baseline on every beat, with its driving input
    cards = []
    for b in beats:
        r = next((r for r in rows if r["beat"] == b and is_base(r)), None)
        if r is None:
            continue
        cards.append(f'<figure class="card"><video src="media/{r["ctrl"]}" autoplay muted loop playsinline preload="auto">'
                     f'</video><figcaption><div class="cap">{b} · driving input</div><div class="chips"><span class="chip">'
                     'real plate + pose from the delivered take</span></div></figcaption></figure>')
        cards.append(card(r, f"{b} · output"))
    sec.append(("Baseline on every beat", "Input on the left, generated clip on the right. Same settings for all "
                "four beats.", "pairs", cards))
    # 2. one-at-a-time changes on the beat with the most clips
    main_beat = Counter(r["beat"] for r in rows).most_common(1)[0][0]
    rs = [r for r in rows if r["beat"] == main_beat]
    rs.sort(key=lambda r: (not is_base(r), r["diff"]))
    if len(rs) > 2:
        sec.append((f"{main_beat}: one setting changed at a time", "Each clip changes one thing from the baseline "
                    "(first card). Same seed, so differences come from the setting.", "grid",
                    [card(r, main_beat) for r in rs]))
    # 3. seeds on the other beats
    rs = [r for r in rows if r["beat"] != main_beat and r["diff"] and all(d.startswith("seed") for d in r["diff"])]
    if rs:
        pairs = []
        for r in sorted(rs, key=lambda r: r["beat"]):
            b0 = next((x for x in rows if x["beat"] == r["beat"] and is_base(x)), None)
            if b0:
                pairs += [card(b0, f"{r['beat']} · seed {b0['set']['seed']}"), card(r, f"{r['beat']} · seed {r['set']['seed']}")]
        sec.append(("Seed spread", "Same settings, another seed: how much of the difference is luck.", "pairs", pairs))

    head = "".join(f"<th>{t}<small>{'↑' if bt == 'high' else '↓'}</small></th>" for _, t, bt, _ in COLS)
    trs = []
    for r in sorted(rows, key=lambda r: (r["beat"], not is_base(r), r["diff"])):
        what = ", ".join(r["diff"]) or "baseline"
        trs.append(f"<tr><td>{r['beat']}</td><td class='what'>{html.escape(what)}</td>"
                   + "".join(cell(r, c) for c, _, _, _ in COLS) + f"<td>{r['gen_s'] / 60:.1f}</td></tr>")
    notes = open(a.notes).read() if a.notes else ""
    basetxt = (f"guidance {base['guidance']}, VACE scale {base['cond']}, {base['steps']} steps, shift {base['shift']}, "
               f"seed {base['seed']}, {base['refs']} reference images, mask {base['mask']}")
    body = []
    for title, sub, kind, cards in sec:
        body.append(f'<section><h2>{title}</h2><p class="sub">{sub}</p><div class="{kind}">{"".join(cards)}</div></section>')
    page = TEMPLATE.format(title=html.escape(a.title), n=len(rows), base=html.escape(basetxt), notes=notes,
                           sections="".join(body), head=head, rows="".join(trs),
                           prompt=html.escape(next(r["prompt"] for r in rows if r["beat"] == main_beat)))
    open(os.path.join(out, "index.html"), "w").write(page)
    print("wrote", os.path.join(out, "index.html"), f"({len(rows)} clips)")


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700&family=IBM+Plex+Sans:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {{
  /* layout: one reading column for text, wide video grids below; platform-yellow accent like the tactile line */
  --bg: #f4f5f2; --panel: #ffffff; --ink: #1d2226; --muted: #5d666d; --line: #d9ddd8; --accent: #c99700;
  --accent-soft: #fff3c4; --good: #1f7a4d; --good-soft: #dff2e7;
  --display: "Archivo", "Helvetica Neue", Arial, sans-serif; --body: "IBM Plex Sans", "Segoe UI", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #15191c; --panel: #1d2327; --ink: #e7eae6; --muted: #9aa3a8; --line: #313a40; --accent: #f0c23a;
  --accent-soft: #3a3214; --good: #63c792; --good-soft: #17352a; color-scheme: dark; }} }}
:root[data-theme="dark"] {{ --bg: #15191c; --panel: #1d2327; --ink: #e7eae6; --muted: #9aa3a8; --line: #313a40;
  --accent: #f0c23a; --accent-soft: #3a3214; --good: #63c792; --good-soft: #17352a; color-scheme: dark; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; }}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.55 var(--body); padding: 32px 20px 64px; }}
main {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 40px; }}
header {{ border-left: 4px solid var(--accent); padding-left: 16px; max-width: 70ch; }}
h1, h2 {{ font-family: var(--display); text-wrap: balance; margin: 0; }}
h1 {{ font-size: 30px; font-weight: 700; letter-spacing: -0.01em; }}
h2 {{ font-size: 21px; font-weight: 700; }}
.lede {{ color: var(--muted); margin: 6px 0 0; }}
.sub {{ color: var(--muted); margin: 4px 0 14px; max-width: 70ch; }}
.notes {{ max-width: 76ch; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 18px 22px; }}
.notes h3 {{ font-family: var(--display); font-size: 16px; margin: 14px 0 6px; }}
.notes h3:first-child {{ margin-top: 0; }}
.notes ul {{ margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 4px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }}
.pairs {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }}
@media (min-width: 1000px) {{ .pairs {{ grid-template-columns: repeat(4, 1fr); }} }}
.card {{ margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }}
.card video {{ width: 100%; aspect-ratio: 840 / 580; display: block; background: #000; }}
figcaption {{ padding: 8px 10px 10px; display: flex; flex-direction: column; gap: 5px; }}
.cap {{ font-family: var(--display); font-weight: 500; font-size: 14px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.chip {{ font: 12px/1.6 var(--mono); background: var(--accent-soft); color: var(--ink); padding: 0 6px; border-radius: 4px; }}
.chip.base {{ background: var(--good-soft); color: var(--good); }}
.stats {{ font: 12px/1.4 var(--mono); color: var(--muted); font-variant-numeric: tabular-nums; }}
.tablewrap {{ overflow-x: auto; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }}
table {{ border-collapse: collapse; width: 100%; font: 13px/1.4 var(--mono); font-variant-numeric: tabular-nums; }}
th, td {{ padding: 7px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }}
th {{ font-family: var(--body); font-weight: 500; color: var(--muted); position: sticky; top: 0; background: var(--panel); }}
th small {{ margin-left: 3px; color: var(--accent); }}
td:first-child, th:first-child, td.what, th:nth-child(2) {{ text-align: left; }}
td.what {{ font-family: var(--body); white-space: normal; min-width: 170px; }}
td.best {{ color: var(--good); font-weight: 500; background: var(--good-soft); }}
tr:last-child td {{ border-bottom: 0; }}
.legend {{ color: var(--muted); font-size: 13px; max-width: 80ch; margin-top: 10px; }}
.legend dt {{ font-family: var(--mono); color: var(--ink); display: inline; }}
.legend dd {{ display: inline; margin: 0 0 0 4px; }}
.legend div {{ margin-bottom: 3px; }}
details {{ max-width: 80ch; color: var(--muted); font-size: 13px; }}
summary {{ cursor: pointer; color: var(--ink); }}
summary:focus-visible, video:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ video {{ animation: none; }} }}
</style></head>
<body><main>
<header><h1>{title}</h1>
<p class="lede">Wan2.1-VACE-14B on the fixed GP02 view: {n} clips of 49 frames (3 s at 16 fps, 1280×720), two invented
characters from reference images, motion driven by the poses of the delivered takes. Baseline: {base}. Previews are
cropped to the bench area.</p></header>
{notes}
{sections}
<section><h2>All scores</h2><p class="sub">Best value per beat is marked green. The pose-match ceiling (the delivered
take scored against its own poses) is 0.91 on A15.</p>
<div class="tablewrap"><table><thead><tr><th>beat</th><th>what changed</th>{head}<th>min</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<dl class="legend">
<div><dt>pose match</dt><dd>share of driving joints the generated people hit (within 15% of body height)</dd></div>
<div><dt>id swap</dt><dd>frames where her torso is more mustard than his</dd></div>
<div><dt>ΔE</dt><dd>hue distance of the torso to the reference sweater (lightness ignored: studio vs. hard sun)</dd></div>
<div><dt>drift</dt><dd>frame-to-frame spread of torso hue</dd></div>
<div><dt>flicker</dt><dd>motion-compensated frame difference inside the people region</dd></div>
<div><dt>seam, bg error</dt><dd>difference to the real plate next to and away from the mask (the final composite pastes the plate back anyway)</dd></div>
</dl></section>
<details><summary>Prompt used for the main beat</summary><p>{prompt}</p></details>
</main></body></html>
"""

if __name__ == "__main__":
    main()
