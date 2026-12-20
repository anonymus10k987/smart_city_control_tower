"""Clean grid maps for the report: calm terrain, solid routes, clear markers.

Terrain is drawn in very light greys separated by thin white gutters, so routes
drawn on top in solid black or dark grey stand out. Blocked cells are dark grey.
"""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TERRAIN = ["#ffffff", "#f2f2f2", "#e2e2e2", "#cfcfcf"]   # road, grass, mud, ford
BLOCKED = "#6a6a6a"
NAMES = ["road", "grass", "mud", "ford"]


def base_map(ax, grid, row0=0, col0=0, tick_step=None):
    """Terrain with white cell gutters; axes labelled with real grid coordinates."""
    n_r, n_c = grid.shape
    img = np.where(grid < 0, 4, grid)
    ax.imshow(img, cmap=ListedColormap(TERRAIN + [BLOCKED]), vmin=0, vmax=4,
              interpolation="nearest", zorder=0)
    ax.set_xticks(np.arange(-.5, n_c, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_r, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=2, labelsize=7, pad=1.5)
    step = tick_step or (5 if max(n_r, n_c) > 12 else 1)
    ax.set_xticks(range(0, n_c, step))
    ax.set_yticks(range(0, n_r, step))
    ax.set_xticklabels([str(col0 + i) for i in range(0, n_c, step)])
    ax.set_yticklabels([str(row0 + i) for i in range(0, n_r, step)])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    ax.set_xlim(-.5, n_c - .5)
    ax.set_ylim(n_r - .5, -.5)


def terrain_handles(terrain_cost=None):
    out = []
    for i, t in enumerate(NAMES):
        lab = f"{t} ({terrain_cost[t]})" if terrain_cost else t
        out.append(Patch(facecolor=TERRAIN[i], edgecolor="#9a9a9a", linewidth=0.5, label=lab))
    out.append(Patch(facecolor=BLOCKED, edgecolor=BLOCKED, label="blocked"))
    return out


def split_steps(cells):
    """Break a path where it jumps more than one cell (drift, game hand-over), so no false diagonals."""
    segs, cur = [], [cells[0]]
    for a, b in zip(cells[:-1], cells[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 2:   # a drift step (one move + one push) stays joined
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    return [s for s in segs if len(s) > 1]


def route(ax, cells, color="black", lw=1.6, offset=(0.0, 0.0), z=4, under=None):
    """Solid route through cell centres. `under` draws a wider band below it first."""
    for seg in split_steps(list(cells)):
        xs = [c + offset[1] for _, c in seg]
        ys = [r + offset[0] for r, _ in seg]
        if under:
            ax.plot(xs, ys, color=under[0], lw=under[1], solid_capstyle="round",
                    solid_joinstyle="round", zorder=z - 0.5)
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)


def marker(ax, rc, kind, size=7, label=None, z=6):
    """Shared point markers: depot/start, goal, rival start."""
    style = {"start": dict(marker="^", mfc="white", mec="black"),
             "goal": dict(marker="s", mfc="black", mec="black"),
             "stop": dict(marker="s", mfc="white", mec="black"),
             "rival": dict(marker="o", mfc="white", mec="#555555")}[kind]
    ax.plot(rc[1], rc[0], ls="", ms=size, mew=1.1, zorder=z, label=label, **style)


def marker_handle(kind, label, size=6):
    style = {"start": dict(marker="^", mfc="white", mec="black"),
             "goal": dict(marker="s", mfc="black", mec="black"),
             "stop": dict(marker="s", mfc="white", mec="black"),
             "rival": dict(marker="o", mfc="white", mec="#555555")}[kind]
    return Line2D([], [], ls="", ms=size, mew=1.1, label=label, **style)


def line_handle(label, color="black", lw=1.6, under=None, marker=None, ms=4):
    if under:
        # a two-tone line handle drawn as the wide band; the legend shows the band colour
        return Line2D([], [], color=under[0], lw=under[1], label=label, solid_capstyle="round")
    return Line2D([], [], color=color, lw=lw, label=label, marker=marker, ms=ms)


def zone(ax, mask, hatch="////", color="#4d4d4d"):
    """Hatch exactly the cells of a zone and outline its border along cell edges."""
    from matplotlib.patches import Rectangle
    n_r, n_c = mask.shape
    for r in range(n_r):
        for c in range(n_c):
            if mask[r, c]:
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, hatch=hatch, edgecolor=color,
                                       linewidth=0, zorder=1))
    segs = []
    for r in range(n_r):
        for c in range(n_c):
            if not mask[r, c]:
                continue
            if r == 0 or not mask[r - 1, c]:
                segs.append(((c - .5, c + .5), (r - .5, r - .5)))
            if r == n_r - 1 or not mask[r + 1, c]:
                segs.append(((c - .5, c + .5), (r + .5, r + .5)))
            if c == 0 or not mask[r, c - 1]:
                segs.append(((c - .5, c - .5), (r - .5, r + .5)))
            if c == n_c - 1 or not mask[r, c + 1]:
                segs.append(((c + .5, c + .5), (r - .5, r + .5)))
    for xs, ys in segs:
        ax.plot(xs, ys, color="black", lw=1.1, zorder=1.2, solid_capstyle="projecting")


def draw_game(ax, G, o, upto=None):
    """One rival game: numbered positions after each turn for both agents, slipped moves dashed,
    slip turns in square boxes, the goal outlined. upto = last turn to show (None = all)."""
    sub = G.ctx.grid[G.r0:G.r0 + G.w, G.c0:G.c0 + G.w]
    base_map(ax, sub, row0=G.r0, col0=G.c0, tick_step=1)
    tr = o["trace"] if upto is None else o["trace"][:2 * upto + 1]
    # positions after each turn: vehicle after its move (odd trace index), rival after its reply (even)
    vpos = [tr[0][0]] + [tr[i][0] for i in range(1, len(tr), 2)]
    rpos = [tr[0][1]] + [tr[i][1] for i in range(2, len(tr), 2)]
    vpos = [(r - G.r0, c - G.c0) for r, c in vpos]
    rpos = [(r - G.r0, c - G.c0) for r, c in rpos]
    slipped = {m["turn"] for m in o["moves"] if m["slipped"] and (upto is None or m["turn"] <= upto)}
    VO, RO = (-0.14, -0.14), (0.14, 0.14)     # vehicle drawn up-left of the cell centre, rival down-right

    def arrows(pos, off, color, lw, dashed_turns=()):
        for t in range(1, len(pos)):
            a_, b_ = pos[t - 1], pos[t]
            if a_ == b_:
                continue
            dr, dc = b_[0] - a_[0], b_[1] - a_[1]
            side = 0.09 if (dr > 0 or dc > 0) else -0.09      # opposite directions get opposite sides
            pr, pc = (0, side) if dc == 0 else (side, 0)
            ax.annotate("", xy=(b_[1] + off[1] + pc, b_[0] + off[0] + pr),
                        xytext=(a_[1] + off[1] + pc, a_[0] + off[0] + pr),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7,
                                        linestyle=(0, (3, 2)) if t in dashed_turns else "-",
                                        shrinkA=7, shrinkB=7), zorder=4)

    arrows(rpos, RO, "#7a7a7a", 1.2)
    arrows(vpos, VO, "black", 1.5, dashed_turns=slipped)

    def labels(pos, corner, face, edge, txt, boxed=()):
        """Turn numbers in a corner of the cell; a cell visited again gets the next number beside it."""
        seen = {}
        for t, cell in enumerate(pos):
            k = seen.get(cell, 0)
            seen[cell] = k + 1
            x = cell[1] + corner[1] + (0.24 * k if corner[1] < 0 else -0.24 * k)
            y = cell[0] + corner[0]
            ax.text(x, y, str(t), ha="center", va="center", fontsize=5.4, color=txt, zorder=7,
                    bbox=dict(boxstyle="square,pad=0.2" if t in boxed else "circle,pad=0.2", fc=face, ec=edge, lw=0.7))

    labels(vpos, (-0.3, -0.3), "black", "black", "white", boxed=slipped)
    labels(rpos, (0.3, 0.3), "white", "#7a7a7a", "#4d4d4d")
    goal = (G.goal[0] - G.r0, G.goal[1] - G.c0)
    ax.plot(goal[1], goal[0], "s", mfc="none", mec="black", ms=15, mew=1.6, zorder=3)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    if upto is None:
        ax.set_title(f"{G.w}x{G.w} window: {o['outcome']} in {o['turns']} turns, {o['slips']} slips", fontsize=8)
    else:
        ax.set_title(f"{G.w}x{G.w} window: after turn {upto} of {o['turns']} ({len(slipped)} slips so far)", fontsize=8)
    return vpos, rpos, slipped


def game_strip(fig_or_axes, G, o, only=None):
    """The rival game as a strip of small maps, one per turn: where both agents are after the turn,
    the move each just made (arrow), and what the vehicle planned vs did."""
    axes = fig_or_axes
    sub = G.ctx.grid[G.r0:G.r0 + G.w, G.c0:G.c0 + G.w]
    tr = o["trace"]
    goal = (G.goal[0] - G.r0, G.goal[1] - G.c0)
    rel = lambda p: (p[0] - G.r0, p[1] - G.c0)
    frames = [(0, rel(tr[0][0]), rel(tr[0][1]), None, None)]
    for m in o["moves"]:
        t = m["turn"]
        v_before = rel(tr[2 * t - 2][0])
        v_after = rel(tr[2 * t - 1][0])
        r_before = rel(tr[2 * t - 1][1])
        r_after = rel(tr[2 * t][1]) if 2 * t < len(tr) else r_before
        frames.append((t, v_after, r_after, (v_before, v_after, m), (r_before, r_after)))
    if only is not None:
        frames = frames[only:only + 1]
    names = {"N": "north", "S": "south", "E": "east", "W": "west", "wait": "wait"}
    for ax, (t, vp, rp, vmove, rmove) in zip(axes, frames):
        base_map(ax, sub, row0=G.r0, col0=G.c0, tick_step=2)
        ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        ax.plot(goal[1], goal[0], "s", mfc="none", mec="black", ms=9, mew=1.4, zorder=3)
        if vmove:
            a_, b_, m = vmove
            if a_ != b_:
                ax.annotate("", xy=(b_[1], b_[0]), xytext=(a_[1], a_[0]),
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3, mutation_scale=8,
                                            linestyle=(0, (2, 1.2)) if m["slipped"] else "-", shrinkA=0, shrinkB=5), zorder=5)
            ra, rb = rmove
            if ra != rb:
                ax.annotate("", xy=(rb[1], rb[0]), xytext=(ra[1], ra[0]),
                            arrowprops=dict(arrowstyle="-|>", color="#808080", lw=1.1, mutation_scale=7,
                                            shrinkA=0, shrinkB=5), zorder=4)
            if m["slipped"]:
                title = f"Turn {t}: planned {names[m['planned'][0]]}, slipped " + ("and stayed" if m["done"][0] == "wait" else names[m["done"][0]])
            else:
                title = f"Turn {t}: vehicle {names[m['done'][0]]}"
        else:
            title = "Start"
        ax.plot(rp[1], rp[0], "o", mfc="white", mec="#555555", ms=7, mew=1.3, zorder=6)
        ax.plot(vp[1], vp[0], "o", mfc="black", mec="black", ms=7, zorder=7)
        ax.set_title(title, fontsize=6.3, pad=2.5, fontweight="bold" if vmove and vmove[2]["slipped"] else "normal")
    for ax in axes[len(frames):]:
        ax.axis("off")
