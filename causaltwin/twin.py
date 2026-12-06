"""Fit and serialize a causal dynamic model; simulate all action arms with shared noise."""

from itertools import combinations, product
import numpy as np
from scipy.special import expit
from lightgbm import Booster
from sklearn.linear_model import Ridge, LogisticRegression
from .core import tree, season, future


def fit_twin(frame, blocks, sensors, events, graph, fit_end, seed, weighted=False):
    t = frame.minute.to_numpy()
    trans = (
        (t < fit_end - 1)
        & frame.machine.eq(frame.machine.shift(-1)).to_numpy()
        & (frame.failure.to_numpy() == 0)
    )
    if "maintenance" in frame:
        trans &= frame.maintenance.eq(0).to_numpy()
    levels = [s for s in sensors if s in graph["ancestors"]]
    event_parents = [e for e in events if e in graph["ancestors"]]
    names = levels + event_parents
    models = {}
    residuals = []

    def features(keys):
        return np.column_stack([season(t)] + [blocks[s] for s in keys])

    for name in levels:
        parents = [e["source"] for e in graph["edges"] if e["target"] == name]
        keys = [name] + [n for n in names if n in parents and n != name]
        X = features(keys)[trans]
        delta = (np.roll(frame[name].to_numpy(), -1) - frame[name].to_numpy())[trans]
        w = np.exp((t[trans] - fit_end) / max(fit_end / 2, 1)) if weighted else None
        model = Ridge(alpha=1.2).fit(X, delta, sample_weight=w)
        err = delta - model.predict(X)
        residual = tree(seed, n_estimators=16).fit(X, err, sample_weight=w)
        noise = err - residual.booster_.predict(X, num_threads=1)
        residuals.append(noise)
        models[name] = dict(
            keys=keys,
            coef=model.coef_.tolist(),
            b=float(model.intercept_),
            tree=residual.booster_.model_to_string(),
            support=frame.loc[t < fit_end, name].quantile([0, 1]).tolist(),
        )
    hp = [e["source"] for e in graph["edges"] if e["target"] == "failure" and e["source"] in names]
    X = features(hp)
    y = future(frame, 20)
    ok = (t < fit_end - 20) & np.isfinite(y)
    if len(np.unique(y[ok])) < 2:
        b = float(np.log((y[ok].sum() + 0.5) / (len(y[ok]) - y[ok].sum() + 0.5)))
        coef = np.zeros(X.shape[1])
    else:
        logistic = LogisticRegression(max_iter=700, C=4).fit(X[ok], y[ok])
        b = float(logistic.intercept_[0])
        coef = logistic.coef_[0]
    rng = np.random.default_rng(seed)
    aligned = (
        np.column_stack(residuals + [frame.loc[trans, e].to_numpy() for e in event_parents])
        if names
        else np.zeros((trans.sum(), 0))
    )
    sample = rng.choice(len(aligned), min(len(aligned), 4096), replace=False)
    return dict(
        names=names,
        levels=levels,
        event_parents=event_parents,
        models=models,
        noise=aligned[sample].tolist(),
        hazard=dict(parents=hp, coef=coef.tolist(), b=b),
    )


class Twin:
    def __init__(self, spec):
        self.spec = spec
        self.names = spec["names"]
        self.levels = spec["levels"]
        self.noise = np.array(spec["noise"])
        self.models = []

        def ids(names):
            return [2 + self.names.index(n) * 7 + j for n in names for j in range(7)]

        for n in self.levels:
            m = spec["models"][n]
            self.models.append(
                (
                    np.array([0, 1] + ids(m["keys"])),
                    np.array(m["coef"]),
                    m["b"],
                    Booster(model_str=m["tree"]),
                    m["support"],
                )
            )
        h = spec["hazard"]
        self.hids = np.array([0, 1] + ids(h["parents"]))
        self.hcoef = np.array(h["coef"])
        self.hb = h["b"]

    def roll(self, state, minute, scenarios, horizon=120, replicas=100, seed=777):
        rng = np.random.default_rng(seed)
        A = len(scenarios)
        R = replicas
        N = len(self.names)
        block = np.tile(np.array([state[n] for n in self.names]).reshape(1, N, 7), (A * R, 1, 1))
        surv = np.ones(A * R)
        for step in range(horizon):
            seasonal = season([minute + step])[0]
            X = np.column_stack([np.tile(seasonal, (A * R, 1)), block.reshape(A * R, N * 7)])
            # The head represents a 20-step event probability, converted to 4-step survival.
            if step % 4 == 0:
                p = expit(X[:, self.hids] @ self.hcoef + self.hb)
                surv *= np.maximum(1 - p, 1e-12) ** (min(4, horizon - step) / 20)
            innovations = np.tile(self.noise[rng.integers(0, len(self.noise), R)], (A, 1))
            nxt = innovations.copy()
            for j, (ids, coef, b, tree_model, support) in enumerate(self.models):
                Z = np.ascontiguousarray(X[:, ids])
                delta = Z @ coef + b + tree_model.predict(Z, num_threads=1)
                nxt[:, j] = np.clip(block[:, j, 0] + delta + innovations[:, j], *support)
            for i, action in enumerate(scenarios):
                for n, v in action.items():
                    if n in self.names:
                        nxt[i * R : (i + 1) * R, self.names.index(n)] = v
            block[:, :, 1:4] = block[:, :, :3].copy()
            block[:, :, 0] = nxt
            block[:, :, 4:] += (nxt[:, :, None] - block[:, :, 4:]) * np.array(
                [2 / 11, 2 / 61, 2 / 301]
            )
        return 1 - surv.reshape(A, R).mean(axis=1)


def action_menu(current, support, scales, levers, damper=True):
    rows = [{"id": "baseline", "name": "No change", "settings": {}, "cost": 0.0}]
    seen = set()

    def add(settings):
        key = tuple(sorted(settings.items()))
        if key in seen:
            return
        seen.add(key)
        cost = sum(levers[n][1] * abs(v - current[n]) / scales[n] for n, v in settings.items())
        if cost < 1e-6:
            return
        label = " · ".join(
            f"{n.upper() if n == 'rpm' else n.capitalize()} {v - current[n]:+.2f}"
            for n, v in settings.items()
        )
        rows.append(dict(id=f"a{len(rows):02}", name=label, settings=settings, cost=float(cost)))

    def change(n, delta):
        return float(np.clip(current[n] + levers[n][0] * delta, *support[n]))

    for n in levers:
        for delta in [0.04, 0.08, 0.12, 0.16, 0.20]:
            add({n: change(n, delta)})
    for a, b in combinations(levers, 2):
        for da, db in product([0.06, 0.12, 0.20], repeat=2):
            add({a: change(a, da), b: change(b, db)})
    if damper:
        rows.append(dict(id="damper", name="Vibration damper", settings={"damper": 1.0}, cost=0.3))
    return rows


def choose(rows, budget=3.0, target=0.4, band=None, ambiguous=False):
    base = rows[0]["risk"]
    candidates = [
        r for r in rows[1:] if r["path"] and r["cost"] <= budget + 1e-9 and r["risk"] < base - 1e-9
    ]
    best = min(candidates, key=lambda r: (r["risk"], r["cost"]), default=rows[0])
    hits = [r for r in candidates if r["risk"] <= base * (1 - target)]
    pick = min(hits, key=lambda r: (r["cost"], r["risk"])) if hits else best
    gain = base - pick["risk"]
    if ambiguous:
        reason = "An intervention changed a proxy. Resolve hidden-state ambiguity first."
    elif not candidates:
        reason = "No supported causal action improves the baseline within this budget."
    elif band is None:
        reason = "No independent effect-calibration sample is available."
    elif gain <= band:
        reason = "The effect interval includes zero."
    else:
        reason = None
    return dict(
        action=None if reason else pick["id"],
        candidate=pick["id"],
        budget_best=best["id"],
        target_met=bool(hits),
        gain=float(gain),
        abstained=bool(reason),
        reason=reason,
    )


def conformal(errors, coverage=0.8):
    if not errors:
        return None
    ordered = sorted(errors)
    k = int(np.ceil((len(ordered) + 1) * coverage))
    return float(ordered[k - 1]) if k <= len(ordered) else None
