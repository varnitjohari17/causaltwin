"""Chronological learning/replay pipeline. The oracle is only used after fitting."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from . import plant
from .core import sensor_features, discover, future, lead_lag, season
from .detector import Detector
from .twin import fit_twin, Twin, action_menu, choose, conformal
from .evidence import audit, edge_metrics, drift_report, bundle


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf8")


def points(t, v):
    return [[int(a), round(float(b), 5)] for a, b in zip(t, v)]


def select_cases(frame, score, lo, hi, count, horizon):
    idx = np.flatnonzero(
        (frame.minute >= lo) & (frame.minute < hi - horizon) & np.isfinite(future(frame, horizon))
    )
    # Select up to one alert per machine before permitting another non-overlapping incident.
    valid = []
    for m, g in frame.iloc[idx].groupby("machine", sort=True):
        if len(g):
            pos = g.index.to_numpy()
            valid.append(pos[np.argmax(score[pos])])
    best = sorted(valid, key=lambda i: -score[i])[:count]
    for i in idx[np.argsort(-score[idx], kind="stable")]:
        if len(best) >= count:
            break
        if all(
            frame.machine.iat[i] != frame.machine.iat[j]
            or abs(frame.minute.iat[i] - frame.minute.iat[j]) >= horizon
            for j in best
        ):
            best.append(int(i))
    return best


def audited_graph(frame, sensors, events, roles, seed):
    g = discover(frame, sensors, events, roles, seed)
    audits, q = audit(frame, sensors, roles.get("randomized_audits", []))
    original = g["edges"]
    if q:
        g = discover(frame, sensors, events, roles, seed, quarantine=q)
    verified = {(a["actuation"], a["sensor"]) for a in audits}
    for e in g["edges"]:
        if (e["source"], e["target"]) in verified:
            e["evidence"] = "logged randomized actuation"
            e["confidence"] = min(1.0, e["margin"] / 3) * 0.85
    g.update(audit=audits, quarantined=q, first_pass_edges=len(original))
    return g


def baseline_graphs(frame, sensors, truth, graph):
    from sklearn.linear_model import Lasso
    from sklearn.preprocessing import StandardScaler

    pairs = []
    lasso = []
    fit = frame.machine.eq(frame.machine.shift(-1)).to_numpy()
    for target in sensors + ["failure"]:
        names = [s for s in sensors if s != target]
        X = StandardScaler().fit_transform(frame.loc[fit, names])
        y = np.roll(frame[target].to_numpy(), -1)[fit]
        y = (y - y.mean()) / max(y.std(), 1e-9)
        corr = X.T @ y / len(y)
        model = Lasso(alpha=0.025, max_iter=2000).fit(X, y)
        for i, n in enumerate(names):
            if abs(corr[i]) >= 0.20:
                pairs.append(dict(source=n, target=target))
            if abs(model.coef_[i]) > 1e-8:
                lasso.append(dict(source=n, target=target))
    return {
        "decoy_gate": edge_metrics(graph["edges"], truth, sensors),
        "correlation": edge_metrics(pairs, truth, sensors),
        "lagged_lasso": edge_metrics(lasso, truth, sensors),
    }


def build(
    dest,
    seed=7,
    machines=6,
    steps=3200,
    replicas=100,
    oracle_reps=300,
    case_count=5,
    hidden=False,
    source=None,
    config=None,
    cal_errors=None,
    refresh=False,
):
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose an empty output directory for this run.")
    dest.mkdir(parents=True, exist_ok=True)
    synthetic = source is None
    if synthetic:
        frame = plant.generate(seed, machines, steps, hidden)
        sensors = list(plant.SENSORS)
        events = list(plant.EVENTS)
        levers = plant.LEVERS
        roles = {
            "exogenous": ["load", "noise"],
            "notifications": ["alarm_v", "alarm_t"],
            "randomized_audits": ["damper"],
        }
    else:
        frame = source.reset_index(drop=True)
        sensors = config["sensors"]
        events = config["events"]
        levers = config.get("levers", {})
        roles = config.get("roles", {})
        steps = int(frame.minute.max()) + 1
        machines = frame.machine.nunique()
    horizon = 120 if synthetic else int(config.get("horizon", 120))
    fit_end = int(0.48 * steps)
    cal_end = int(0.62 * steps)
    test_start = int(0.76 * steps)
    t = frame.minute.to_numpy()
    y = future(frame, horizon)
    if horizon < 1 or fit_end * 0.23 <= horizon or np.sum(t < fit_end) < 80:
        raise ValueError("Provide longer sequences or reduce the prediction horizon.")
    train = frame.loc[t < fit_end].reset_index(drop=True)
    print(f"[1/5] Discovering on {len(train)} rows", flush=True)
    g = audited_graph(train, sensors, events, roles, seed)
    blocks = sensor_features(frame, sensors + events)
    print(
        f"[2/5] Fitting four detector views and {len(g['ancestors'])} ancestor mechanisms",
        flush=True,
    )

    def fold_ancestors(cut):
        subset = train.loc[train.minute < cut].reset_index(drop=True)
        return audited_graph(subset, sensors, events, roles, seed)["ancestors"]

    detector = Detector(frame, blocks, sensors, events, g["ancestors"], seed).fit(
        y, t, fit_end, cal_end, test_start, horizon, fold_ancestors
    )
    from .scoring import serialize

    save(dest / "detector.json", serialize(detector, sensors, events, frame, y, fit_end, horizon))
    spec = fit_twin(frame, blocks, sensors, events, g, fit_end, seed)
    twin = Twin(spec)
    save(dest / "twin.json", spec)
    support = {n: train[n].quantile([0, 1]).tolist() for n in levers}
    scales = {n: max(float(train[n].std()), 1e-8) for n in levers}
    cal_cases = (
        select_cases(frame, detector.probs, cal_end, test_start, max(5, case_count), horizon)
        if synthetic
        else []
    )
    test_cases = select_cases(frame, detector.probs, test_start, steps, case_count, horizon)
    tests = []
    errors = [] if synthetic else list(cal_errors or [])

    def replay(i, part):
        machine = frame.machine.iat[i]
        minute = int(t[i])
        state = {n: blocks[n][i].tolist() for n in spec["names"]}
        current = {n: float(frame[n].iat[i]) for n in sensors}
        rows = action_menu(current, support, scales, levers, "damper" in events)
        acts = [r["settings"] for r in rows]
        risk = twin.roll(state, minute, acts, horizon, replicas, seed + i)
        naive = detector.naive(i, acts)
        actual = [None] * len(rows)
        if synthetic:
            init = np.array([current[n] for n in sensors])
            init[5] = frame["_true_wear"].iat[i]
            actual = plant.oracle(
                init, acts, minute, int(0.686 * steps), horizon, oracle_reps, seed + 80000 + i
            )
        for k, r in enumerate(rows):
            path = all(n in g["ancestors"] for n in acts[k])
            r.update(
                risk=float(risk[k]),
                oracle=float(actual[k]) if synthetic else None,
                naive=float(naive[k]),
                gain=float(risk[0] - risk[k]),
                path=path,
            )
        ix = np.flatnonzero((frame.machine == machine) & (t <= minute) & (t > minute - 180))
        traces = {n: points(t[ix], frame[n].to_numpy()[ix]) for n in sensors}
        traces["detector"] = points(t[ix], detector.probs[ix])
        return dict(
            id=f"{machine}-{minute}",
            machine=machine,
            minute=minute,
            state=state,
            current=current,
            alert=float(detector.probs[i]),
            alert_fired=bool(detector.probs[i] >= 0.30),
            seed=int(seed + i),
            traces=traces,
            events=[
                dict(minute=int(t[j]), type=n)
                for j in ix[-50:]
                for n in events
                if frame[n].iat[j] > 0
            ][-12:],
            actions=rows,
            partition=part,
            observed_failure=bool(y[i]) if np.isfinite(y[i]) else None,
        )

    print(f"[3/5] Calibrating effects on {len(cal_cases)} incidents", flush=True)
    for i in cal_cases:
        a = replay(i, "calibration")["actions"]
        errors.append(max(abs(r["gain"] - (a[0]["oracle"] - r["oracle"])) for r in a))
    band = conformal(errors)
    ambiguous = bool(
        set(g["quarantined"]) & set(roles.get("critical_proxies", ["wear"] if synthetic else []))
    )
    print(f"[4/5] Replaying {len(test_cases)} held-out incidents", flush=True)
    for i in test_cases:
        incident = replay(i, "test")
        for r in incident["actions"]:
            r["interval"] = (
                [max(-1.0, r["gain"] - band), min(1.0, r["gain"] + band)]
                if band is not None
                else None
            )
        incident["decision"] = choose(incident["actions"], band=band, ambiguous=ambiguous)
        tests.append(incident)
    data_name = "Synthetic fleet" if synthetic else config.get("name", "Imported telemetry")
    corr = {
        s: float(np.corrcoef(train[s], train.failure)[0, 1])
        if train[s].std() and train.failure.std()
        else 0.0
        for s in sensors + events
    }
    roles_map = {
        s: (
            "actionable lever"
            if s in levers
            else "exogenous"
            if s in roles.get("exogenous", [])
            else "sensor"
        )
        for s in sensors
    }
    roles_map.update(
        {
            e: ("notification" if e in roles.get("notifications", []) else "logged event")
            for e in events
        }
    )
    roles_map["failure"] = "endpoint"
    metrics = {"detector": detector.metrics}
    if synthetic:
        metrics["discovery"] = baseline_graphs(train, sensors, plant.TRUTH, g)
        metrics["policy"] = policy_metrics(tests)
    print("[5/5] Comparing windows and writing evidence", flush=True)
    drift = None
    if steps - test_start >= 200:
        recent = frame.loc[t >= test_start].reset_index(drop=True)
        revised = audited_graph(recent, sensors, events, roles, seed + 1)
        drift = drift_report(g, revised, train, recent, sensors)
        # Shadow refit: latest-window mechanisms have a separate artifact, never used in held-out metrics.
        rblocks = sensor_features(recent, sensors + events)
        shadow = fit_twin(recent, rblocks, sensors, events, revised, steps, seed + 1, weighted=True)
        save(dest / "shadow_twin.json", shadow)
        drift["refreshed_edges"] = len(revised["edges"])
        drift["new_events"] = [e for e in events if not train[e].any() and recent[e].any()]
        for label, lo, hi in [("reference", fit_end, cal_end), ("latest", test_start, steps)]:
            mask = (t >= lo) & (t < hi - horizon) & np.isfinite(y)
            if mask.any():
                drift[label + "_calibration_error"] = float(
                    abs(np.mean(detector.probs[mask] - y[mask]))
                )
        drift["triggers"] = []
        if any(abs(v) > 0.35 for v in drift["standardized_shifts"].values()):
            drift["triggers"].append("sensor mean shift")
        if (
            drift.get("latest_calibration_error", 0)
            > drift.get("reference_calibration_error", 0) + 0.05
        ):
            drift["triggers"].append("detector calibration drift")
        if drift["new_events"]:
            drift["triggers"].append("new event type")
        drift["residual_checks"] = {}
        clean = (
            frame.machine.eq(frame.machine.shift(-1)).to_numpy() & frame.failure.eq(0).to_numpy()
        )
        if "maintenance" in frame:
            clean &= frame.maintenance.eq(0).to_numpy()
        for j, n in enumerate(twin.levels):
            mask = clean & (t >= fit_end) & (t < cal_end - 1)
            latest = clean & (t >= test_start)
            if mask.sum() < 20 or latest.sum() < 20:
                continue
            m = spec["models"][n]
            X = np.column_stack([season(t)] + [blocks[k] for k in m["keys"]])
            predicted = (
                X @ np.array(m["coef"]) + m["b"] + twin.models[j][3].predict(X, num_threads=1)
            )
            residual = (np.roll(frame[n].to_numpy(), -1) - frame[n].to_numpy()) - predicted
            means = pd.DataFrame({"machine": frame.machine, "chunk": t // 60, "error": residual})

            def windows(indices):
                gr = means[indices].groupby(["machine", "chunk"]).error.agg(["mean", "count"])
                return gr.loc[gr["count"] >= 30, "mean"].to_numpy()

            base = windows(mask)
            new = windows(latest)
            if len(base) < 3 or not len(new):
                continue
            spread = float(base.std(ddof=1))
            excursions = int((abs(new - base.mean()) > 3 * max(spread, 1e-9)).sum())
            drift["residual_checks"][n] = {
                "reference_window_sd": spread,
                "recent_windows": len(new),
                "outside_3sd": excursions,
            }
            if excursions > max(1, 0.1 * len(new)):
                drift["triggers"].append(n + " transition residual drift")
    report = dict(
        version=1,
        dataset=data_name,
        synthetic=synthetic,
        seed=seed,
        steps=steps,
        machines=machines,
        samples=len(frame),
        failures=int(frame.failure.sum()),
        horizon=horizon,
        replicas=replicas,
        oracle_replicas=oracle_reps if synthetic else None,
        split=[fit_end, cal_end, test_start],
        support=support,
        scales=scales,
        levers=levers,
        ambiguous=ambiguous,
        graph=g,
        metrics=metrics,
        variables=roles_map,
        role_priors=roles,
        correlation=corr,
        incidents=tests,
        band=band,
        calibration_incidents=len(errors),
        calibration_method="80% split conformal on per-incident maximum absolute effect error",
        drift=drift,
        asymmetry=lead_lag(train, events, seed=seed),
    )
    alerts = []
    for machine, group in frame.loc[t >= test_start].groupby("machine", sort=False):
        ids = group.index.to_numpy()
        scores = detector.probs[ids]
        high = scores >= 0.30
        for k in np.flatnonzero(high & ~np.r_[False, high[:-1]]):
            alerts.append({"machine": machine, "minute": int(t[ids[k]]), "risk": float(scores[k])})
    save(dest / "alerts.json", alerts)
    bundle(dest / "okf", report)
    save(dest / "report.json", report)
    return report


def policy_metrics(cases):
    out = []
    claims = held = intervals = covered = 0
    for i in cases:
        rows = i["actions"]
        base = rows[0]
        eligible = [r for r in rows if r["cost"] <= 3 + 1e-9]
        chosen = next(r for r in rows if r["id"] == i["decision"]["budget_best"])
        naive = min(eligible, key=lambda r: r["naive"])
        optimal = min(eligible, key=lambda r: r["oracle"])
        corr = (
            spearmanr([r["risk"] for r in rows], [r["oracle"] for r in rows]).statistic
            if len({r["risk"] for r in rows}) > 1 and len({r["oracle"] for r in rows}) > 1
            else None
        )
        for r in rows:
            if r["interval"]:
                intervals += 1
                covered += int(
                    r["interval"][0] - 1e-10
                    <= base["oracle"] - r["oracle"]
                    <= r["interval"][1] + 1e-10
                )
        if base["risk"] > 0 and chosen["risk"] <= 0.6 * base["risk"]:
            claims += 1
            held += int(base["oracle"] > 0 and chosen["oracle"] <= 0.6 * base["oracle"])
        out.append(
            dict(
                id=i["id"],
                twin=base["oracle"] - chosen["oracle"],
                naive=base["oracle"] - naive["oracle"],
                best=base["oracle"] - optimal["oracle"],
                spearman=float(corr) if corr is not None and np.isfinite(corr) else None,
            )
        )
    return dict(
        incidents=out,
        claims=claims,
        verified_claims=held,
        effect_coverage=covered / intervals if intervals else None,
        abstentions=sum(i["decision"]["abstained"] for i in cases),
        mean_gain={
            k: float(np.mean([r[k] for r in out])) if out else None
            for k in ["twin", "naive", "best"]
        },
    )
