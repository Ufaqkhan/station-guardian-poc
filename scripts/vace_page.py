"""Build a free-form comparison page from a JSON spec (same look as vace_report.py).

  python scripts/vace_page.py spec.json out_dir
spec = {"title": ..., "lede": "<html>", "notes": "<html fragment>",
        "sections": [{"title": ..., "sub": ..., "cols": 4,
                      "items": [{"label": ..., "clip": "path.mkv|.mp4", "chips": [...], "stats": "..."}]}],
        "table": {"head": [...], "rows": [[...], ...], "best": {"col index": "high"|"low"}, "note": ...}}
Writes out_dir/index.html and out_dir/media/*.mp4 (bench-area crop, native pixels).
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import vace_report  # noqa: E402

CSS = re.search(r"<style>(.*?)</style>", vace_report.TEMPLATE, re.S).group(1).replace("{{", "{").replace("}}", "}")


def main(spec_path, out):
    spec = json.load(open(spec_path))
    media = os.path.join(out, "media")
    os.makedirs(media, exist_ok=True)
    secs = []
    for s in spec["sections"]:
        cards = []
        for it in s["items"]:
            src = it["clip"]
            if src.endswith(".mkv") and os.path.exists(src[:-4] + ".mp4"):
                src = src[:-4] + ".mp4"
            name = os.path.basename(src).rsplit(".", 1)[0] + ".mp4"
            vace_report.encode(src, os.path.join(media, name))
            chips = "".join(f'<span class="chip{" base" if c.startswith("=") else ""}">{html.escape(c.lstrip("="))}</span>'
                            for c in it.get("chips", []))
            stats = f'<div class="stats">{html.escape(it["stats"])}</div>' if it.get("stats") else ""
            cards.append(f'<figure class="card"><video src="media/{name}" autoplay muted loop playsinline preload="auto">'
                         f'</video><figcaption><div class="cap">{html.escape(it["label"])}</div>'
                         f'<div class="chips">{chips}</div>{stats}</figcaption></figure>')
        cols = s.get("cols", 4)
        secs.append(f'<section><h2>{html.escape(s["title"])}</h2><p class="sub">{s.get("sub", "")}</p>'
                    f'<div class="grid c{cols}">{"".join(cards)}</div></section>')
    tab = ""
    if spec.get("table"):
        t = spec["table"]
        best = {}
        for ci, how in t.get("best", {}).items():
            ci = int(ci)
            v = [r[ci] for r in t["rows"] if isinstance(r[ci], (int, float))]
            if v:
                best[ci] = max(v) if how == "high" else min(v)
        head = "".join(f"<th>{html.escape(h)}</th>" for h in t["head"])
        rows = []
        for r in t["rows"]:
            tds = []
            for ci, v in enumerate(r):
                cls = ' class="best"' if best.get(ci) == v and isinstance(v, (int, float)) else ""
                cls = ' class="what"' if ci == 1 and not cls else cls
                tds.append(f"<td{cls}>{html.escape(str(v))}</td>")
            rows.append("<tr>" + "".join(tds) + "</tr>")
        tab = (f'<section><h2>{html.escape(t.get("title", "Scores"))}</h2><p class="sub">{t.get("note", "")}</p>'
               f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
               f'</div></section>')
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(spec["title"])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700&family=IBM+Plex+Sans:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}
.grid.c3 {{ grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); }}
@media (min-width: 1000px) {{ .grid.c4 {{ grid-template-columns: repeat(4, 1fr); }} .grid.c3 {{ grid-template-columns: repeat(3, 1fr); }}
  .grid.c2 {{ grid-template-columns: repeat(2, 1fr); }} }}
</style></head>
<body><main>
<header><h1>{html.escape(spec["title"])}</h1><p class="lede">{spec.get("lede", "")}</p></header>
{spec.get("notes", "")}
{"".join(secs)}
{tab}
</main></body></html>
"""
    open(os.path.join(out, "index.html"), "w").write(page)
    print("wrote", os.path.join(out, "index.html"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
