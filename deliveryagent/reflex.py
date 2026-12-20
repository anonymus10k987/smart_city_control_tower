"""A simple reflex agent, used in Part A.4 to show why it fails in our city.

Rule (condition -> action), looking only at the current percept:
    if a neighbouring free cell is closer (Manhattan) to the nearest
    undelivered stop than my cell, step to the first such cell (N, S, E, W);
    else step to the first free neighbour.
It has no memory, so it cannot know it has been here before.
"""


def run_reflex(problem, max_steps=200):
    W = problem.world
    s = problem.initial()
    cells = [W.cell(s[0])]
    for _ in range(max_steps):
        if problem.is_goal(s):
            return True, cells, s
        r, c = W.cell(s[0])
        U = [st for i, st in enumerate(problem.stops) if not s[1] >> i & 1]
        tr, tc = min(U, key=lambda u: abs(u[0] - r) + abs(u[1] - c))
        here = abs(tr - r) + abs(tc - c)
        succ = list(problem.successors(s))
        better = [x for x in succ
                  if abs(tr - W.cell(x[1][0])[0]) + abs(tc - W.cell(x[1][0])[1]) < here]
        a, s2, _ = (better or succ)[0]
        cells.extend(problem.path_cells(s, [a])[1:])
        s = s2
    return problem.is_goal(s), cells, s
