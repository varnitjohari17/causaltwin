"""Machine-local time alignment, features, conditional decoys and discovery."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from lightgbm import LGBMRegressor


def tree(seed, **kwargs):
    return LGBMRegressor(
        n_estimators=kwargs.pop("n_estimators", 48),
        num_leaves=9,
        learning_rate=0.09,
        min_child_samples=32,
        random_state=seed,
        verbosity=-1,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        **kwargs,
    )


def season(t):
    a = np.asarray(t) * 2 * np.pi / 1440
    return np.column_stack([np.sin(a), np.cos(a)])


def future(frame, horizon):
    def label(s):
        return s.shift(-1).iloc[::-1].rolling(horizon, min_periods=horizon).max().iloc[::-1]

    return frame.groupby("machine", sort=False).failure.transform(label).to_numpy()


def sensor_features(frame, sensors):
    parts = {}
    by = frame.groupby("machine", sort=False)
    for s in sensors:
        x = frame[s]
        block = [x] + [by[s].shift(k).fillna(by[s].transform("first")) for k in [1, 2, 3]]
        for span in [10, 60, 300]:
            block.append(by[s].transform(lambda v: v.ewm(span=span, adjust=False).mean()))
        parts[s] = np.column_stack(block)
    return parts


def event_counts(frame, events, window, forward=False):
    if not events:
        return np.zeros((len(frame), 0))
    counts = []
    for _, g in frame.groupby("machine", sort=False):
        a = g[events].to_numpy()
        prefix = np.vstack([np.zeros((1, len(events))), a.cumsum(axis=0)])
        i = np.arange(len(g))
        counts.append(
            prefix[np.minimum(i + window + 1, len(g))] - prefix[i + 1]
            if forward
            else prefix[i + 1] - prefix[np.maximum(0, i + 1 - window)]
        )
    return np.vstack(counts)


def tf(counts):
    return np.where(counts > 0, 1 + np.log1p(counts), 0.0)


def idf(a):
    return 1 + np.log((len(a) + 1) / ((a > 0).sum(axis=0) + 1))


class EventView:
    def fit(self, counts, y):
        self.idf = idf(counts)
        x = self.normalize(counts)
        self.centroid = x[y == 1].mean(axis=0) if (y == 1).any() else np.zeros(x.shape[1])
        self.centroid /= max(np.linalg.norm(self.centroid), 1e-9)
        self.svd = (
            TruncatedSVD(min(3, x.shape[1]), random_state=0).fit(x) if x.shape[1] > 1 else None
        )
        return self

    def normalize(self, counts):
        x = tf(counts) * self.idf
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def transform(self, counts):
        x = self.normalize(counts)
        return np.column_stack(
            [
                (tf(counts) * self.idf).sum(axis=1),
                x @ self.centroid,
                self.svd.transform(x) if self.svd else x,
            ]
        )


def lead_lag(frame, events, window=20, shifts=120, seed=7):
    if len(events) < 2:
        return []
    backward = event_counts(frame, events, window)
    forward = event_counts(frame, events, window, True)
    # The backward discovery window strictly precedes the anchor.
    backward = np.vstack(
        [
            np.vstack([np.zeros((1, len(events))), backward[g.index][:-1]])
            for _, g in frame.groupby("machine", sort=False)
        ]
    )
    asym = tf(forward) * idf(forward) - tf(backward) * idf(backward)
    anchors = frame[events].to_numpy(dtype=float)
    count = np.maximum(1, anchors.sum(axis=0))[:, None]
    obs = anchors.T @ asym / count
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in frame.groupby("machine", sort=False)]
    null = []
    for _ in range(shifts):
        shifted = np.vstack([np.roll(asym[ix], rng.integers(1, len(ix)), axis=0) for ix in groups])
        null.append(anchors.T @ shifted / count)
    z = (obs - np.mean(null, axis=0)) / np.maximum(np.std(null, axis=0), 1e-7)
    return sorted(
        [
            dict(source=a, target=b, z=round(float(z[i, j]), 3))
            for i, a in enumerate(events)
            for j, b in enumerate(events)
            if i != j
        ],
        key=lambda e: -abs(e["z"]),
    )


def phantom(frame, names, events, seed):
    rng = np.random.default_rng(seed)
    x = frame[names].to_numpy()
    out = np.zeros_like(x)
    groups = [g.index.to_numpy() for _, g in frame.groupby("machine", sort=False)]
    for j, name in enumerate(names):
        other = np.column_stack([np.delete(x, j, axis=1), season(frame.minute)])
        if name in events:
            y = (x[:, j] > 0).astype(int)
            p = (
                LogisticRegression(max_iter=120).fit(other, y).predict_proba(other)[:, 1]
                if len(np.unique(y)) == 2
                else np.full(len(y), y.mean())
            )
            out[:, j] = rng.binomial(1, p)
        else:
            mean = Ridge(alpha=2).fit(other, x[:, j]).predict(other)
            resid = x[:, j] - mean
            for ix in groups:
                offset = rng.integers(max(1, len(ix) // 8), max(2, 7 * len(ix) // 8))
                out[ix, j] = mean[ix] + np.roll(resid[ix], offset)
    return out


def threshold(w, q):
    w = np.asarray(w)
    for t in sorted(set(abs(w)) - {0.0}):
        if (1 + (w <= -t).sum()) / max(1, (w >= t).sum()) <= q:
            return float(t)
    return None


def discover(frame, sensors, events, roles, seed=7, quarantine=()):
    frame = frame.reset_index(drop=True)
    names = sensors + events
    real = frame[names].to_numpy()
    decoy = phantom(frame, names, events, seed)
    same = frame.machine.eq(frame.machine.shift(-1)).to_numpy()
    good = same & frame.failure.eq(0).to_numpy()
    if "maintenance" in frame:
        good &= frame.maintenance.eq(0).to_numpy()
    rows = []
    for ti, target in enumerate(sensors + ["failure"]):
        if target in roles.get("exogenous", []):
            continue
        candidates = [
            i
            for i, n in enumerate(names)
            if n != target
            and n not in roles.get("notifications", [])
            and n not in quarantine
            and n != "maintenance"
        ]
        if not candidates:
            continue
        match = good.copy() if target != "failure" else same.copy()
        # The next failure is an observed binary endpoint. Self-history controls persistence.
        if target == "failure":
            y = np.roll(frame.failure.to_numpy(), -1)
            control = season(frame.minute)
        else:
            v = frame[target].to_numpy()
            y = np.roll(v, -1) - v
            control = np.column_stack([v, season(frame.minute)])
        if np.std(y[match]) < 1e-9:
            continue
        design = np.column_stack([real[:, candidates], decoy[:, candidates], control])[match]
        X = StandardScaler().fit_transform(design)
        Y = (y[match] - y[match].mean()) / max(np.std(y[match]), 1e-8)
        lasso = Lasso(alpha=0.014, max_iter=2400).fit(X, Y)
        model = tree(seed + ti, importance_type="gain").fit(X, Y)
        k = len(candidates)
        stats = []
        for imp in [abs(lasso.coef_), model.feature_importances_]:
            d = imp[:k] - imp[k : 2 * k]
            stats.append(d / max(float(np.quantile(abs(d), 0.95)), 1e-8))
        for i, w in zip(candidates, stats[0] + stats[1]):
            rows.append(dict(source=names[i], target=target, w=float(w)))
    allw = [r["w"] for r in rows]
    cuts = {q: threshold(allw, q) for q in [0.2, 0.1]}
    edges = []
    for r in rows:
        q = 0.1 if r["target"] == "failure" else 0.2
        t = cuts[q]
        if t is not None and r["w"] >= t:
            margin = r["w"] / max(t, 1e-9)
            edges.append(
                dict(
                    **r,
                    q=q,
                    threshold=t,
                    margin=margin,
                    confidence=0.65 * min(1.0, margin / 3),
                    evidence="decoy-gated",
                    status="admitted",
                )
            )
    direction = {(r["source"], r["target"]): r["w"] for r in edges}
    edges = [r for r in edges if direction.get((r["target"], r["source"]), 0) <= 5 * r["w"]]
    return dict(
        edges=edges,
        scores=rows,
        thresholds={str(k): v for k, v in cuts.items()},
        ancestors=sorted(ancestors(edges, "failure")),
    )


def ancestors(edges, node):
    result = set()
    stack = [node]
    while stack:
        child = stack.pop()
        for e in edges:
            p = e["source"]
            if e["target"] == child and p not in result and p != node:
                stack.append(p)
                result.add(p)
    return result


def align(telemetry, events, sensors, event_types, frequency="1min", max_gap=10):
    """As-of join irregular sensors onto the end of each bin, per machine.
    A long gap starts a new sequence so lags and labels never cross an outage.
    Events are counted within (time - frequency, time]. A failure is a point event.
    """
    from pandas.tseries.frequencies import to_offset

    freq = to_offset(frequency)
    if freq.nanos <= 0 or max_gap < 0:
        raise ValueError("frequency must be positive and max_gap nonnegative")
    telemetry = telemetry.copy()
    events = events.copy()
    for table in (telemetry, events):
        table["time"] = pd.to_datetime(table.time, utc=True, format="mixed")
    if not sensors or not len(telemetry):
        raise ValueError("Telemetry needs sensor readings.")
    frames = []
    for machine, g in telemetry.groupby("machine", sort=True):
        g = g.sort_values("time").set_index("time")
        bounds = pd.date_range(g.index.min().ceil(freq), g.index.max().ceil(freq), freq=freq)
        readings = g[sensors].apply(pd.to_numeric, errors="raise").groupby(level=0).last()
        # Stamp each individual sensor, so stale values cannot be refreshed by another sensor's row.
        out = pd.DataFrame(index=bounds)
        for s in sensors:
            series = readings[s].dropna()
            out[s] = series.reindex(bounds, method="ffill", tolerance=freq * max_gap)
        ev = events.loc[events.machine.eq(machine)].copy()
        if len(ev):
            ev["bin"] = ev.time.dt.ceil(freq)
            counts = ev.groupby(["bin", "type"]).size().unstack(fill_value=0)
        else:
            counts = pd.DataFrame()
        for e in event_types + ["failure"]:
            out[e] = counts[e].reindex(bounds, fill_value=0).to_numpy() if e in counts else 0
        out["failure"] = (out.failure > 0).astype(int)
        out["minute"] = np.arange(len(out))
        valid = out[sensors].notna().all(axis=1)
        groups = (valid & ~valid.shift(fill_value=False)).cumsum()
        out["machine"] = [f"{machine}~{i}" for i in groups]
        out["time"] = bounds
        frames.append(out[valid])
    return pd.concat(frames, ignore_index=True)
