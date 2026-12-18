"""stats.py -- frozen statistical procedures (protocol.evaluation.statistics). Unit of analysis = split."""
import numpy as np
from scipy import stats as sps


def nadeau_bengio(diff, n_train, n_test):
    """Corrected resampled t-test on per-split paired differences (two-sided). Returns (t, p)."""
    d = np.asarray(diff, float); d = d[np.isfinite(d)]; k = len(d)
    if k < 3: return float("nan"), float("nan")
    v = d.var(ddof=1)
    if v == 0: return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * v)
    return float(t), float(2 * (1 - sps.t.cdf(abs(t), df=k - 1)))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(np.where(np.isfinite(p), p, np.inf)); m = int(np.isfinite(p).sum())
    adj = np.full(len(p), np.nan); run = 0.0
    for rank, i in enumerate(order[:m]):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def cohen_dz(diff):
    d = np.asarray(diff, float); d = d[np.isfinite(d)]
    return float(d.mean() / d.std(ddof=1)) if len(d) > 2 and d.std(ddof=1) > 0 else float("nan")


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def bootstrap_ci(values, seed, n_boot=10000, level=0.95):
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    if len(v) < 2: return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), (n_boot, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
