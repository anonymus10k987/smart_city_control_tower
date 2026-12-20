"""Editor-style screenshots of real code from the repository, for the report.

Each snippet is cut from the source file by line range, highlighted with Pygments in VS Code's
"Light+" colours, framed like an editor tab and saved as results/figures/code_<name>.png with the
member stamp under it. Usage: python report/word/code_shots.py  (needs node + playwright)."""
import html
import json
import os
import subprocess
import sys

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.style import Style
from pygments.token import Comment, Keyword, Name, Number, Operator, Punctuation, String, Text

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "results", "figures")
STAMP = "Amna Siddiqui (503743) | Faiza Ilyas (506156) | M. Abdullah (505231)"
FONT = os.environ.get("CODE_FONT", os.path.join(HERE, "fonts", "CascadiaMono.ttf"))   # SIL OFL licensed

# (name, file, first line, last line); ranges are found by the function name so they follow the code
SNIPPETS = [
    ("alphabeta", "controltower/game.py", "    def alphabeta(", "        return best, best_move"),
    ("backtracking", "controltower/csp.py", "    def rec():", "        stats[\"backtracks\"] += 1\n        return False"),
    ("validate", "controltower/dispatcher.py", "def validate(", "    return errs"),
]


class LightPlus(Style):
    background_color = "#ffffff"
    styles = {
        Text: "#000000",
        Keyword: "#0000ff",
        Keyword.Namespace: "#af00db",
        Keyword.Constant: "#0000ff",
        Name.Builtin: "#795e26",
        Name.Builtin.Pseudo: "#0000ff",
        Name.Function: "#795e26",
        Name.Class: "#267f99",
        Name.Decorator: "#795e26",
        Name: "#001080",
        String: "#a31515",
        String.Doc: "#a31515",
        Number: "#098658",
        Operator: "#000000",
        Operator.Word: "#0000ff",
        Punctuation: "#000000",
        Comment: "#008000",
    }


def cut(path, start, end):
    lines = open(os.path.join(ROOT, path)).read().split("\n")
    src = "\n".join(lines)
    i = src.index(start)
    first = src[:i].count("\n") + 1
    j = src.index(end, i) + len(end)
    last = src[:j].count("\n") + 1
    return lines[first - 1:last], first


def page(name, path, code_lines, first):
    body = highlight("\n".join(code_lines), PythonLexer(), HtmlFormatter(style=LightPlus, nowrap=True))
    rows = body.rstrip("\n").split("\n")
    gutter = "\n".join(str(first + k) for k in range(len(rows)))
    css = HtmlFormatter(style=LightPlus).get_style_defs(".code")
    parts = path.split("/")
    width = max(430, int(max(len(l.rstrip()) for l in code_lines) * 7.0 + 80))
    crumbs = " &rsaquo; ".join(html.escape(p) for p in parts)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: Mono; src: url('file://{FONT}'); }}
body {{ margin: 0; background: #ffffff; font-family: 'Segoe UI', 'DejaVu Sans', sans-serif; }}
#shot {{ display: inline-block; padding: 10px 10px 4px 10px; background: #ffffff; }}
.win {{ border: 1px solid #c8c8c8; border-radius: 6px; overflow: hidden; width: {width}px;
        box-shadow: 0 1px 4px rgba(0,0,0,.15); }}
.title {{ background: #dddddd; height: 26px; display: flex; align-items: center; font-size: 12px; color: #333; }}
.dots {{ display: flex; gap: 6px; padding: 0 10px; }}
.dots span {{ width: 11px; height: 11px; border-radius: 50%; background: #bbb; display: inline-block; }}
.tname {{ flex: 1; text-align: center; padding-right: 60px; }}
.tabs {{ background: #f3f3f3; display: flex; border-bottom: 1px solid #e5e5e5; }}
.tab {{ background: #ffffff; padding: 6px 14px; font-size: 12px; color: #333; border-top: 1px solid #005fb8;
        border-right: 1px solid #e5e5e5; }}
.tab b {{ color: #3572a5; font-weight: 600; margin-right: 6px; }}
.crumbs {{ font-size: 11px; color: #616161; padding: 3px 14px; background: #ffffff; }}
.editor {{ display: flex; font-family: Mono, 'DejaVu Sans Mono', monospace; font-size: 12.5px; line-height: 18px;
          padding: 4px 0 8px 0; background: #ffffff; }}
.gutter {{ color: #237893; text-align: right; padding: 0 14px 0 10px; white-space: pre; user-select: none; }}
.code {{ white-space: pre; color: #000; flex: 1; padding-right: 10px; }}
.status {{ background: #f3f3f3; color: #444; font-size: 11px; height: 20px; display: flex; align-items: center;
          justify-content: space-between; padding: 0 10px; border-top: 1px solid #e5e5e5; }}
.stamp {{ text-align: center; color: #1f4e9c; font-family: 'Times New Roman', 'Liberation Serif', serif;
          font-size: 11px; padding-top: 6px; }}
{css}
</style></head><body><div id="shot"><div class="win">
<div class="title"><div class="dots"><span></span><span></span><span></span></div>
<div class="tname">{html.escape(parts[-1])} &mdash; smart_city_control_tower</div></div>
<div class="tabs"><div class="tab"><b>py</b>{html.escape(parts[-1])}</div></div>
<div class="crumbs">{crumbs}</div>
<div class="editor"><div class="gutter">{gutter}</div><div class="code">{body}</div></div>
<div class="status"><span>main</span><span>Ln {first}, Col 1 &nbsp; Spaces: 4 &nbsp; UTF-8 &nbsp; Python</span></div>
</div><div class="stamp">{STAMP}</div></div></body></html>"""


def main():
    os.makedirs("/tmp/codeshots", exist_ok=True)
    jobs = []
    meta = {}
    for name, path, start, end in SNIPPETS:
        code, first = cut(path, start, end)
        f = f"/tmp/codeshots/{name}.html"
        with open(f, "w") as fh:
            fh.write(page(name, path, code, first))
        out = os.path.join(FIG, f"code_{name}.png")
        jobs.append({"html": f, "png": out})
        meta[name] = {"file": path, "first": first, "last": first + len(code) - 1}
    js = os.path.join(HERE, "shoot.js")
    subprocess.run(["node", js, json.dumps(jobs)], check=True)
    with open(os.path.join(HERE, "code_shots.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    sys.exit(main())
