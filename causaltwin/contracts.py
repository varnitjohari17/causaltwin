"""Load a user-described plant from mixed-rate CSV measurements and knowledge priors."""

from pathlib import Path
import re, json
import numpy as np
import pandas as pd
import yaml
from .core import align


def load_inputs(telemetry, events, config, priors=None):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    sensors = cfg["sensors"]
    types = cfg.get("events", [])
    cfg["events"] = types
    names = sensors + types
    if (
        not sensors
        or len(set(names)) != len(names)
        or any(
            not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", n)
            or n in {"failure", "machine", "minute", "time", "detector"}
            for n in names
        )
    ):
        raise ValueError(
            "Use distinct lowercase sensor and event names, excluding reserved columns."
        )
    roles = cfg.setdefault("roles", {})
    levers = cfg.setdefault("levers", {})
    if priors:
        for file in sorted((Path(priors) / "variables").glob("*.md")):
            _, head, _ = file.read_text(encoding="utf-8").split("---", 2)
            m = yaml.safe_load(head)
            n = m.get("title", file.stem)
            if n not in names:
                continue
            listed = m.get("x-causaltwin-roles", [m.get("x-causaltwin-role")])
            for role in listed:
                if role in [
                    "exogenous",
                    "notifications",
                    "randomized_audits",
                    "critical_proxies",
                ] and n not in roles.get(role, []):
                    roles.setdefault(role, []).append(n)
            if "x-causaltwin-lever" in m:
                levers[n] = m["x-causaltwin-lever"]
    for role, allowed in [
        ("exogenous", sensors),
        ("critical_proxies", sensors),
        ("notifications", types),
        ("randomized_audits", types),
    ]:
        if not set(roles.get(role, [])) <= set(allowed):
            raise ValueError(f"Unknown variable in {role}")
    for k, (direction, cost) in levers.items():
        if k not in sensors or direction not in [-1, 1] or not np.isfinite(cost) or cost <= 0:
            raise ValueError("A lever needs a sensor name, direction ±1 and positive cost.")
    measured = pd.read_csv(telemetry, dtype={"machine": str})
    if not measured.machine.astype(str).str.fullmatch(r"[a-zA-Z0-9_-]{1,64}").all():
        raise ValueError("Invalid machine ID.")
    if not np.isfinite(measured[sensors].dropna(how="all").fillna(0).to_numpy(dtype=float)).all():
        raise ValueError("Infinite measurements.")
    logs = pd.read_csv(events, dtype={"machine": str})
    unknown = sorted(set(logs.type) - set(types) - {"failure"})
    if unknown:
        raise ValueError("Register new event types in the config: " + ", ".join(map(str, unknown)))
    if set(logs.machine) - set(measured.machine):
        raise ValueError("Event log contains an unknown machine.")
    frame = align(
        measured, logs, sensors, types, cfg.get("frequency", "1min"), int(cfg.get("max_gap", 10))
    )
    return frame, cfg


def export_synthetic(folder, seed=7, machines=6, steps=3200):
    from . import plant

    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    f = plant.generate(seed, machines, steps)
    f["time"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(f.minute, unit="m")
    f[["time", "machine"] + plant.SENSORS].to_csv(p / "telemetry.csv", index=False)
    pd.concat(
        [f.loc[f[e] > 0, ["time", "machine"]].assign(type=e) for e in plant.EVENTS + ["failure"]]
    ).sort_values(["machine", "time"]).to_csv(p / "events.csv", index=False)
    cfg = dict(
        name="Imported fleet",
        sensors=plant.SENSORS,
        events=plant.EVENTS,
        levers=plant.LEVERS,
        horizon=120,
        frequency="1min",
        roles=dict(
            randomized_audits=["damper"],
            notifications=["alarm_v", "alarm_t"],
            exogenous=["load", "noise"],
        ),
    )
    (p / "plant.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
