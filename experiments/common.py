"""Shared helpers: stamped tables (CSV + Markdown + LaTeX), stamped figures, console log."""
import os

import pandas as pd

from deliveryagent.viz import BLUE, add_stamp, plt  # noqa: F401  (B&W style, blue stamp)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
GEN = os.path.join(ROOT, "report", "generated")
for d in (TAB, FIG, GEN):
    os.makedirs(d, exist_ok=True)

_LOG = []


def log(msg=""):
    print(msg, flush=True)
    _LOG.append(str(msg))


def flush_log(stamp, suffix=""):
    with open(os.path.join(OUT, f"console_log{suffix}.txt"), "w") as f:
        f.write(stamp + "\n" + "\n".join(_LOG) + "\n" + stamp + "\n")


def _tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("λ", r"$\lambda$"), ("→", r"$\rightarrow$"), ("≤", r"$\le$")):
        s = s.replace(a, b)
    return s


def save_table(df, name, title, stamp, floatfmt=".2f", tex=True, colfmt=None):
    """CSV (stamp in the first line) + Markdown (title, stamp, table) + LaTeX body for the report."""
    with open(os.path.join(TAB, f"{name}.csv"), "w") as f:
        f.write(f"# {stamp}\n")
        df.to_csv(f, index=False)
    with open(os.path.join(TAB, f"{name}.md"), "w") as f:
        f.write(f"### {title}\n\n_{stamp}_\n\n")
        f.write(df.to_markdown(index=False, floatfmt=floatfmt))
        f.write("\n")
    if tex:
        cols = list(df.columns)
        fmt = colfmt or ("l" + "r" * (len(cols) - 1))
        fmt = fmt.replace("p{", r">{\raggedright\arraybackslash}p{")   # wrapped columns: ragged right, no gaps
        lines = [r"\begin{tabular}{" + fmt + "}", r"\toprule",
                 " & ".join(r"\textbf{" + _tex_escape(c) + "}" for c in cols) + r" \\", r"\midrule"]
        for _, row in df.iterrows():
            cells = []
            for v in row:
                if isinstance(v, float):
                    cells.append(_tex_escape(f"{v:{floatfmt}}"))
                else:
                    cells.append(_tex_escape(v))
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(GEN, f"{name}.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")
    log(f"\n[{name}] {title}\n{stamp}\n" + df.to_string(index=False))


def save_fig(fig, name, stamp, y=None):
    """Save PNG + PDF with the member stamp placed just below everything else in the figure
    (axis labels and legends included), so it never overlaps them."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    low = bb.y0 / fig.get_figheight()
    fig.text(0.5, low - 0.015, stamp, ha="center", va="top", fontsize=6.5, color=BLUE)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.04, dpi=400)
    plt.close(fig)
    log(f"[figure] results/figures/{name}.png")


def pm(m, h, d=1):
    return f"{m:.{d}f} ± {h:.{d}f}"


def fade_terrain(ax, grid, alpha=0.55):
    """Lighten the terrain under a route drawing, but keep blocked cells solid black."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    ax.imshow(np.ones(grid.shape), cmap="gray", vmin=0, vmax=1, alpha=alpha, zorder=1.5)
    blocked = np.ma.masked_where(grid >= 0, np.ones(grid.shape))
    ax.imshow(blocked, cmap=ListedColormap(["#000000"]), vmin=0, vmax=1, zorder=1.6, interpolation="nearest")
