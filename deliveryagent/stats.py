"""Mean with a 95% confidence interval (Student t)."""
import numpy as np
from scipy import stats


def mean_ci(values, conf=0.95):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), 0
    if x.size == 1:
        return float(x[0]), 0.0, 1
    half = stats.t.ppf((1 + conf) / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(half), int(x.size)


def fmt(m, h, digits=1):
    if not np.isfinite(m):
        return "n/a"
    return f"{m:.{digits}f} ± {h:.{digits}f}"
