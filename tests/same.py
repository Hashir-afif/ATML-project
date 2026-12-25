def same(a, b, rel=1e-3):
    """Two training histories agree up to rounding. CPU runs differ by up to about 2e-4 between threads or memory layouts;
    real changes are far larger (clip 2.9 instead of 3: 2e-2, another seed: above 1)."""
    return len(a) == len(b) and all(x.keys() == y.keys() and all(
        x[k] == y[k] or (x[k] is not None and y[k] is not None and abs(x[k] - y[k]) <= rel * max(abs(x[k]), abs(y[k]))) for k in x) for x, y in zip(a, b))
