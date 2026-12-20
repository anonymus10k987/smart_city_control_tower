"""Turn report/main.tex (and the generated tables it includes) into a JSON list of blocks that
build_docx.js renders as a Word report. The LaTeX file stays the single source of the text.

Usage: python report/word/tex2blocks.py  ->  report/word/blocks.json
"""
import json
import os
import re

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(REPORT)
FIG = os.path.join(ROOT, "results", "figures")

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV",
         "XVI", "XVII", "XVIII", "XIX", "XX"]

SYMBOLS = {
    r"\le": "≤", r"\ge": "≥", r"\ne": "≠", r"\pm": "±", r"\times": "×", r"\cdot": "·", r"\in": "∈",
    r"\notin": "∉", r"\emptyset": "∅", r"\Rightarrow": "⇒", r"\rightarrow": "→", r"\to": "→", r"\gets": "←",
    r"\alpha": "α", r"\beta": "β", r"\lambda": "λ", r"\mid": " | ", r"\bmod": " mod ", r"\max": "max",
    r"\min": "min", r"\arg": "arg ", r"\ldots": "…", r"\cup": "∪", r"\infty": "∞", r"\sim": "~",
    r"\lbrace": "{", r"\rbrace": "}", r"\{": "{", r"\}": "}", r"\,": "\u2009", r"\;": " ", r"\!": "",
    r"\quad": "  ", r"\%": "%", r"\_": "_", r"\&": "&", r"\#": "#", r"\textbackslash{}": "\\",
}


def run(t, **k):
    d = {"t": t}
    d.update({a: True for a, v in k.items() if v})
    return d


def merge(runs):
    out = []
    for r in runs:
        if not r["t"]:
            continue
        if out and {k: v for k, v in out[-1].items() if k != "t"} == {k: v for k, v in r.items() if k != "t"}:
            out[-1]["t"] += r["t"]
        else:
            out.append(dict(r))
    return out


def brace(s, i):
    """s[i] == '{'; return (content, index after the matching brace)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces: " + s[i:i + 60])


def math_runs(m, base=None):
    """LaTeX math -> runs. Single Latin letters become italic, _{..}/^{..} become sub/superscripts."""
    base = dict(base or {})
    out = []
    i = 0
    while i < len(m):
        c = m[i]
        if m.startswith(r"\text{", i) or m.startswith(r"\mathrm{", i) or m.startswith(r"\textit{", i):
            j = m.index("{", i)
            inner, i = brace(m, j)
            out += [dict(base, t=x["t"]) if "i" not in x else x for x in text_runs(inner, base)]
            continue
        if m.startswith(r"\mathbf{", i):
            inner, i = brace(m, m.index("{", i))
            out += [dict(r, b=True) for r in math_runs(inner, base)]
            continue
        if m.startswith(r"\mathcal{", i):
            inner, i = brace(m, m.index("{", i))
            out.append(dict(base, t={"N": "𝒩"}.get(inner, inner), i=True))
            continue
        if m.startswith(r"\sqrt{", i):
            inner, i = brace(m, m.index("{", i))
            out.append(dict(base, t="√("))
            out += math_runs(inner, base)
            out.append(dict(base, t=")"))
            continue
        if m.startswith(r"\textsc{", i):
            inner, i = brace(m, m.index("{", i))
            out.append(dict(base, t=inner.upper()))
            continue
        if c == "\\":
            mm = re.match(r"\\([a-zA-Z]+|.)", m[i:])
            cmd = mm.group(0)
            if cmd in SYMBOLS:
                out.append(dict(base, t=SYMBOLS[cmd]))
            elif cmd in (r"\left", r"\right", r"\big", r"\Big"):
                pass
            else:
                out.append(dict(base, t=cmd[1:]))
            i += len(cmd)
            continue
        if c in "_^":
            key = "sub" if c == "_" else "sup"
            if i + 1 < len(m) and m[i + 1] == "{":
                inner, i = brace(m, i + 1)
            else:
                inner, i = m[i + 1], i + 2
            out += [dict(r, **{key: True}) for r in math_runs(inner, base)]
            continue
        if c.isalpha():
            j = i
            while j < len(m) and m[j].isalpha():
                j += 1
            word = m[i:j]
            out.append(dict(base, t=word, i=True) if len(word) == 1 else dict(base, t=word))
            i = j
            continue
        if c == "{" or c == "}":
            i += 1
            continue
        if c == "~":
            out.append(dict(base, t="\u00a0"))
            i += 1
            continue
        out.append(dict(base, t={"-": "−", "|": "|"}.get(c, c)))
        i += 1
    for r in out:
        r.pop("code", None)
    return out


def text_runs(s, base=None):
    """LaTeX text -> list of runs with i/b/code/sub/sup flags."""
    base = dict(base or {})
    s = s.replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–")
    out = []
    buf = ""

    def flush():
        nonlocal buf
        if buf:
            out.append(dict(base, t=buf))
            buf = ""

    i = 0
    while i < len(s):
        c = s[i]
        if c == "$":
            j = s.index("$", i + 1)
            flush()
            out += math_runs(s[i + 1:j], base)
            i = j + 1
            continue
        if c == "\\":
            mm = re.match(r"\\([a-zA-Z]+\*?|.)", s[i:])
            cmd = mm.group(0)
            name = mm.group(1)
            k = i + len(cmd)
            if name in ("texttt", "emph", "textbf", "textit", "textsc", "url", "path") and k < len(s) and s[k] == "{":
                inner, k2 = brace(s, k)
                flush()
                flag = {"texttt": "code", "url": "code", "path": "code", "emph": "i", "textit": "i",
                        "textbf": "b", "textsc": None}[name]
                sub = text_runs(inner, base)
                if flag == "code":
                    sub = [dict(r, t=r["t"].replace("—", "---").replace("–", "--")) for r in sub]
                if flag:
                    sub = [dict(r, **{flag: True}) for r in sub]
                else:
                    sub = [dict(r, t=r["t"].upper()) for r in sub]
                out += sub
                i = k2
                continue
            if name in ("cite",):
                inner, k2 = brace(s, k)
                flush()
                out.append(dict(base, t="[" + ", ".join(str(CITES[x.strip()]) for x in inner.split(",")) + "]"))
                i = k2
                continue
            if name == "ref":
                inner, k2 = brace(s, k)
                buf += LABELS.get(inner, "??")
                i = k2
                continue
            if name in ("label", "setlength", "vspace", "hspace"):
                if k < len(s) and s[k] == "{":
                    _, k = brace(s, k)
                    if name == "setlength" and k < len(s) and s[k] == "{":
                        _, k = brace(s, k)
                i = k
                continue
            if name in ("par", "noindent", "centering", "footnotesize", "small", "scriptsize", "sloppy"):
                i = k
                continue
            if cmd in SYMBOLS:
                buf += SYMBOLS[cmd]
                i = k
                continue
            if cmd == r"\ ":
                buf += " "
                i = k
                continue
            buf += name
            i = k
            continue
        if c == "~":
            buf += "\u00a0"
            i += 1
            continue
        if c in "{}":
            i += 1
            continue
        buf += c
        i += 1
    flush()
    return merge(out)


def clean_par(s):
    return re.sub(r"\s+", " ", s).strip()


def parse_tabular(src):
    """A booktabs tabular (as written by save_table) -> header row + body rows (each a list of runs)."""
    if "\\midrule" not in src:
        body = src[src.index("\\toprule") + len("\\toprule"):src.index("\\bottomrule")]
        head = None
    else:
        body = src[src.index("\\midrule") + len("\\midrule"):src.index("\\bottomrule")]
        head = src[src.index("\\toprule") + len("\\toprule"):src.index("\\midrule")]

    def cells(line):
        line = line.strip()
        if line.endswith("\\\\"):
            line = line[:-2]
        return [text_runs(c.strip()) for c in line.split(" & ")]

    hdr = cells(head.strip()) if head else None
    rows = [cells(l) for l in body.strip().split("\n") if l.strip()]
    spec = re.match(r"\\begin\{tabular\}\{(.*)\}\s*$", src.strip().split("\n")[0]).group(1)
    return hdr, rows, spec


def img(name, frac):
    path = os.path.join(FIG, name.replace(".pdf", ".png"))
    w, h = Image.open(path).size
    return {"path": path, "frac": frac, "aspect": h / w}


# ---------------------------------------------------------------- pass 1: numbering
TEX = open(os.path.join(REPORT, "main.tex")).read()
doc = TEX[TEX.index("\\begin{document}"):TEX.index("\\end{document}")]
LABELS, CITES = {}, {}
counters = {"table": 0, "figure": 0, "algorithm": 0}
for m in re.finditer(r"\\begin\{(table|figure|algorithm)\}|\\caption\{|\\label\{([^}]*)\}", doc):
    if m.group(1):
        env = m.group(1)
    elif m.group(0).startswith("\\caption"):
        counters[env] += 1
    elif m.group(2):
        lab = m.group(2)
        kind = lab.split(":")[0]
        n = counters[{"tab": "table", "fig": "figure", "alg": "algorithm"}[kind]]
        LABELS[lab] = ROMAN[n - 1] if kind == "tab" else str(n)
for k, m in enumerate(re.finditer(r"\\bibitem\{([^}]*)\}", doc)):
    CITES[m.group(1)] = k + 1

# ---------------------------------------------------------------- pass 2: blocks
blocks = []
title = re.search(r"\\title\{(.*?)\}\n", doc, re.S).group(1)
blocks.append({"type": "title", "runs": text_runs(title)})
blocks.append({"type": "authors", "lines": [
    text_runs("Amna Siddiqui (503743), Faiza Ilyas (506156), M.\\ Abdullah (505231)"),
    text_runs("CS-370 Artificial Intelligence -- Semester Project"),
    text_runs("Instance \\texttt{692e1f34}")]})
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", doc, re.S).group(1)
blocks.append({"type": "abstract", "runs": text_runs(clean_par(abstract))})

body = doc[doc.index("\\end{abstract}") + len("\\end{abstract}"):doc.index("\\begin{thebibliography}")]
sec = 0
sub = 0


def caption_of(s):
    i = s.index("\\caption{")
    c, _ = brace(s, i + len("\\caption"))
    return c


def table_block(s):
    cap = caption_of(s)
    lab = re.search(r"\\label\{([^}]*)\}", s).group(1)
    m = re.search(r"\\tinput\{([^}]*)\}", s)
    if m:
        src = open(os.path.join(REPORT, m.group(1))).read()
    else:
        src = s[s.index("\\begin{tabular}"):s.index("\\end{tabular}") + len("\\end{tabular}")]
    hdr, rows, spec = parse_tabular(src)
    small = "scriptsize" in s
    return {"type": "table", "num": LABELS[lab], "caption": text_runs(cap), "header": hdr, "rows": rows,
            "spec": spec, "small": small, "label": lab}


def figure_items(s):
    items = []
    for mm in re.finditer(r"\\includegraphics\[width=([0-9.]*)\\(linewidth|columnwidth|textwidth)\]\{([^}]*)\}", s):
        items.append(img(mm.group(3), float(mm.group(1) or 1)))
    caps = []
    for mm in re.finditer(r"\\caption\{", s):
        c, _ = brace(s, mm.end() - 1)
        caps.append(c)
    labs = re.findall(r"\\label\{([^}]*)\}", s)
    mins = re.findall(r"\\begin\{minipage\}\[[a-z]\]\{([0-9.]+)\\linewidth\}", s)
    for k, it in enumerate(items):
        it["caption"] = text_runs(caps[k])
        it["num"] = LABELS[labs[k]]
        if mins:
            it["frac"] = float(mins[k])
    return items


ALGS = {
    "alg:ab": [
        (0, r"\textbf{function} AB($s, d, \textit{max}, \alpha, \beta$)"),
        (1, r"nodes $\gets$ nodes $+ 1$"),
        (1, r"\textbf{if} $d = 0$ \textbf{or} terminal($s$) \textbf{then return} $e(s)$"),
        (1, r"$K \gets$ children($s$) sorted (vehicle: by $D$; rival: by distance to vehicle)"),
        (1, r"\textbf{if} \textit{max} \textbf{then}"),
        (2, r"\textbf{for} $c \in K$: $\alpha \gets \max(\alpha$, AB($c, d-1$, false, $\alpha, \beta$))"),
        (3, r"\textbf{if} $\alpha \ge \beta$ \textbf{then break}   ($\beta$ cut-off)"),
        (2, r"\textbf{return} $\alpha$"),
        (1, r"\textbf{else}"),
        (2, r"\textbf{for} $c \in K$: $\beta \gets \min(\beta$, AB($c, d-1$, true, $\alpha, \beta$))"),
        (3, r"\textbf{if} $\alpha \ge \beta$ \textbf{then break}   ($\alpha$ cut-off)"),
        (2, r"\textbf{return} $\beta$"),
    ],
    "alg:bt": [
        (0, r"\textbf{function} BT($A$, dom)"),
        (1, r"\textbf{if} $A$ is complete \textbf{then return} $A$"),
        (1, r"$p \gets \arg\min_{q \notin A} |$dom$(q)|$   (MRV)"),
        (1, r"\textbf{for} $x \in$ dom$(p)$, ordered by extra tour cost \textbf{do}"),
        (2, r"\textbf{if} consistent($p, x, A$) \textbf{then}   (rules (c), (d), (e))"),
        (3, r"$A[p] \gets x$;  $R \gets \emptyset$"),
        (3, r"\textbf{for} $q \notin A$ and $y \in$ dom$(q)$ in the slot of $x$ \textbf{do}"),
        (4, r"\textbf{if not} consistent($q, y, A$) \textbf{then} remove $y$; $R \gets R \cup \{(q, y)\}$"),
        (3, r"\textbf{if} no domain is empty \textbf{and} BT($A$, dom) $\ne$ fail \textbf{then return} $A$"),
        (3, r"restore $R$;  delete $A[p]$"),
        (1, r"\textbf{return} fail"),
    ],
}

# split body into tokens: environments and paragraphs
pat = re.compile(r"\\appendix|\\section\{|\\subsection\{|\\begin\{(table|figure|algorithm|itemize)\}")
appendix = None
pos = 0
pending = ""


def emit_text(t):
    for para in re.split(r"\n\s*\n", t):
        para = clean_par(para)
        if para:
            blocks.append({"type": "p", "runs": text_runs(para)})


while True:
    m = pat.search(body, pos)
    if not m:
        emit_text(body[pos:])
        break
    emit_text(body[pos:m.start()])
    tok = m.group(0)
    if tok == "\\appendix":
        appendix = 0
        pos = m.end()
        continue
    if tok.startswith("\\section"):
        name, pos = brace(body, m.end() - 1)
        sub = 0
        if appendix is not None:
            appendix += 1
            blocks.append({"type": "h1", "text": f"Appendix {chr(64 + appendix)}: {name}", "appendix": True, "newpage": appendix > 1})
        else:
            sec += 1
            blocks.append({"type": "h1", "text": f"{ROMAN[sec - 1]}. {name}"})
        continue
    if tok.startswith("\\subsection"):
        name, pos = brace(body, m.end() - 1)
        sub += 1
        blocks.append({"type": "h2", "text": f"{chr(64 + sub)}. {name}"})
        continue
    env = m.group(1)
    end = body.index("\\end{%s}" % env, m.end())
    chunk = body[m.end():end]
    pos = end + len("\\end{%s}" % env)
    if env == "itemize":
        items = [clean_par(x) for x in re.split(r"\\item(?![a-z])", chunk)[1:]]
        blocks.append({"type": "bullets", "items": [text_runs(x) for x in items]})
    elif env == "algorithm":
        lab = re.search(r"\\label\{([^}]*)\}", chunk).group(1)
        blocks.append({"type": "algorithm", "num": LABELS[lab], "caption": text_runs(caption_of(chunk)),
                       "lines": [{"indent": d, "runs": text_runs(t)} for d, t in ALGS[lab]]})
    elif env == "figure":
        blocks.append({"type": "figure", "items": figure_items(chunk)})
    elif env == "table":
        if "minipage" in chunk:
            parts = re.findall(r"\\begin\{minipage\}.*?\\end\{minipage\}", chunk, re.S)
            blocks.append({"type": "tablepair", "items": [table_block(p) for p in parts]})
        else:
            blocks.append(table_block(chunk))

# rendered code views can sit beside the paragraph that refers to them; the group's own (wider)
# editor screenshots need the full width to stay readable, so they stand alone
SIDE_BY_SIDE_CODE = False
k = 0
while k < len(blocks):
    b = blocks[k]
    if SIDE_BY_SIDE_CODE and b["type"] == "figure" and len(b["items"]) == 1 and "code_" in b["items"][0]["path"]:
        ref = "Fig.\u00a0" + b["items"][0]["num"]
        hit = None
        for d in list(range(1, 5)) + [-1, -2, -3]:
            j = k + d
            if 0 <= j < len(blocks) and blocks[j]["type"] == "p" and ref in "".join(r["t"] for r in blocks[j]["runs"]):
                hit = j
                break
        if hit is not None:
            par = blocks[hit]
            new = {"type": "codefig", "item": b["items"][0], "left": [par]}
            blocks[hit] = new
            del blocks[k]
            continue
    k += 1

refs = []
for mm in re.finditer(r"\\bibitem\{[^}]*\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", doc, re.S):
    refs.append(text_runs(clean_par(mm.group(1))))
# references close the paper body; the appendices follow on a new page
at = next((k for k, b in enumerate(blocks) if b.get("appendix")), len(blocks))
blocks[at:at] = [{"type": "h1", "text": "References", "nonum": True}, {"type": "refs", "items": refs}]

with open(os.path.join(HERE, "blocks.json"), "w") as f:
    json.dump(blocks, f, ensure_ascii=False, indent=1)
print(f"{len(blocks)} blocks, labels {LABELS}")
