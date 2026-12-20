"""Black-and-white figures in IEEE style. Blue is used only for the member stamp."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402

BLUE = "#1f4e9c"
GRAYS = ["#ffffff", "#d9d9d9", "#a6a6a6", "#6e6e6e"]          # road, grass, mud, ford
LINESTYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]
LINECOLORS = ["#000000", "#4d4d4d", "#000000", "#7f7f7f"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "black", "axes.linewidth": 0.6, "savefig.dpi": 300,
})


def add_stamp(fig, stamp, y=-0.01):
    fig.text(0.5, y, stamp, ha="center", va="top", fontsize=6.5, color=BLUE)


def draw_grid(ax, grid, start, stops, terrain_cost=None, known=None, show_ids=True):
    n = grid.shape[0]
    img = np.where(grid < 0, 4, grid)
    cmap = ListedColormap(GRAYS + ["#000000"])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    if known is not None:
        fog = np.ma.masked_where(known, np.ones_like(grid, dtype=float))
        ax.imshow(fog, cmap=ListedColormap(["#000000"]), alpha=0.25, interpolation="nearest")
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="#bdbdbd", linewidth=0.25)
    ax.tick_params(which="minor", length=0)
    step = 5 if n > 12 else 1
    ax.set_xticks(range(0, n, step))
    ax.set_yticks(range(0, n, step))
    ax.plot(start[1], start[0], marker="^", color="white", markeredgecolor="black", markersize=8, zorder=6)
    for i, (r, c) in enumerate(stops):
        ax.plot(c, r, marker="s", color="white", markeredgecolor="black", markersize=8, zorder=6)
        if show_ids:
            ax.text(c, r, str(i + 1), ha="center", va="center", fontsize=6, zorder=7)
    ax.set_xlabel("column")
    ax.set_ylabel("row")


def terrain_legend(ax, terrain_cost, loc="upper left", extra=(), anchor=None, ncol=1):
    names = ["road", "grass", "mud", "ford"]
    handles = [Patch(facecolor=GRAYS[i], edgecolor="black", linewidth=0.4,
                     label=f"{t} ({terrain_cost[t]})") for i, t in enumerate(names)]
    handles.append(Patch(facecolor="black", label="blocked"))
    handles.extend(extra)
    ax.legend(handles=handles, loc=loc, framealpha=0.9, fontsize=6.5, bbox_to_anchor=anchor, ncol=ncol,
              columnspacing=0.8, handlelength=1.2)


def draw_route(ax, cells, k=0, label=None, offset=0.0):
    rr = np.array([c[0] for c in cells]) + offset
    cc = np.array([c[1] for c in cells]) + offset
    ls, mk = LINESTYLES[k % len(LINESTYLES)]
    ax.plot(cc, rr, linestyle=ls, color=LINECOLORS[k % len(LINECOLORS)], linewidth=1.3,
            marker=mk, markersize=2.2, label=label, zorder=5,
            path_effects=[pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()])


def bar_with_ci(ax, labels, means, halves, ylabel, log=False, hatches=None):
    hatches = hatches or ["", "///", "...", "xxx", "\\\\\\", "---", "+++", "ooo"]
    x = np.arange(len(labels))
    for i in range(len(labels)):
        ax.bar(x[i], means[i], yerr=halves[i], color="white", edgecolor="black", hatch=hatches[i % len(hatches)],
               linewidth=0.7, capsize=3, error_kw={"elinewidth": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.4)
    ax.set_axisbelow(True)
