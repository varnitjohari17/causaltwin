"""A synthetic training facility. Only the benchmark calls the structural oracle."""

import numpy as np
import pandas as pd
from scipy.special import expit

SENSORS = ["load", "rpm", "coolant", "lube", "temp", "wear", "vibration", "current", "noise"]
LEVEL = {name: i for i, name in enumerate(SENSORS)}
EVENTS = ["rpm_set", "coolant_set", "lube_set", "damper", "alarm_v", "alarm_t", "maintenance"]
LEVERS = {"rpm": (-1, 3.0), "coolant": (1, 1.0), "lube": (1, 0.7)}
TRUTH = {
    ("load", "rpm"),
    ("load", "temp"),
    ("rpm", "temp"),
    ("coolant", "temp"),
    ("temp", "coolant"),
    ("rpm", "wear"),
    ("temp", "wear"),
    ("lube", "wear"),
    ("wear", "vibration"),
    ("rpm", "vibration"),
    ("rpm", "current"),
    ("load", "current"),
    ("wear", "failure"),
    ("damper", "vibration"),
}
UNITS = {
    "rpm": "speed setting",
    "coolant": "flow setting",
    "lube": "feed setting",
    "temp": "temperature index",
    "wear": "wear index",
    "vibration": "vibration index",
    "load": "load index",
    "current": "current index",
    "noise": "reference channel",
}
SIGMA = np.array([0.042, 0.028, 0.031, 0.032, 0.021, 0.012, 0.054, 0.032, 0.065])


def hazard(wear):
    return 0.00025 + 0.095 * expit((wear - 0.695) / 0.028)


def evolve(x, minute, shifted, noise):
    """Synchronous transitions. All inputs support a batch of independent machines."""
    load, rpm, cool, lube, temp, wear, vib, current, junk = x.T
    seasonal = 0.5 + 0.18 * np.sin(2 * np.pi * minute / 1440)
    targets = (
        seasonal,
        0.18 + 0.68 * load,
        0.26 + 0.34 * temp + 0.10 * shifted * load,
        0.5,
        0.28 + 0.28 * load + 0.60 * rpm - (0.46 - 0.12 * shifted) * cool,
        0.18 + 0.78 * temp + 0.40 * rpm - 0.46 * lube,
        0.05 + 0.91 * wear + 0.12 * rpm,
        0.13 + 0.44 * rpm + 0.32 * load,
        0.5,
    )
    rate = np.array([0.06, 0.055, 0.045, 0.055, 0.21, 0.065, 0.55, 0.36, 0.11])
    return np.clip(
        x + rate * (np.stack(np.broadcast_arrays(*targets), axis=-1) - x) + noise * SIGMA,
        0.015,
        0.985,
    )


def generate(seed=7, machines=6, steps=3200, hidden=False):
    rng = np.random.default_rng(seed)
    x = np.full((machines, len(SENSORS)), 0.48)
    records = np.empty((steps, machines, len(SENSORS)))
    latent = np.empty((steps, machines))
    bits = np.zeros((steps, machines, len(EVENTS)), dtype=int)
    fails = np.zeros((steps, machines), dtype=int)
    timers = np.zeros((machines, 3), int)
    settings = np.zeros((machines, 3))
    for t in range(steps):
        records[t] = x
        latent[t] = x[:, LEVEL["wear"]]
        fails[t] = rng.random(machines) < hazard(latent[t])
        nxt = evolve(x, t, t >= int(0.686 * steps), rng.normal(size=x.shape))
        for j in range(3):
            starts = rng.random(machines) < 0.032
            timers[starts, j] = rng.integers(8, 30, starts.sum())
            settings[starts, j] = rng.uniform(0.15, 0.85, starts.sum())
            bits[t, :, j] = starts
            active = timers[:, j] > 0
            nxt[active, 1 + j] = settings[active, j]
        timers = np.maximum(timers - 1, 0)
        damper = rng.random(machines) < 0.055
        bits[t, :, 3] = damper
        nxt[damper, LEVEL["vibration"]] *= 0.48
        bits[t, :, 4] = (x[:, 6] > 0.66) & (rng.random(machines) < 0.37)
        bits[t, :, 5] = (x[:, 4] > 0.64) & (rng.random(machines) < 0.30)
        maint = rng.random(machines) < 0.0013
        bits[t, :, 6] = maint
        nxt[maint | fails[t].astype(bool), LEVEL["wear"]] = 0.18
        if hidden:  # a damper changes the observed wear proxy, never true damage
            records[t, :, 5] = np.clip(
                0.12
                + 0.76 * x[:, 5]
                + rng.normal(0, 0.022, machines)
                - 0.22 * (bits[max(t - 1, 0), :, 3]),
                0.01,
                0.99,
            )
        x = nxt
    frame = pd.DataFrame(records.transpose(1, 0, 2).reshape(-1, len(SENSORS)), columns=SENSORS)
    frame.insert(0, "minute", np.tile(np.arange(steps), machines))
    frame.insert(0, "machine", np.repeat([f"M-{i + 1:02}" for i in range(machines)], steps))
    frame["failure"] = fails.T.ravel()
    for j, name in enumerate(EVENTS):
        frame[name] = bits[:, :, j].T.ravel()
    # Never passed as a predictor. Used only by the synthetic oracle.
    frame["_true_wear"] = latent.T.ravel()
    return frame


def oracle(initial, scenarios, minute, shift_at, horizon, replicas, seed):
    """Sustained interventions from a shared initial state; risk before the first failure.
    All arms share innovations, future actuation draws, and survival uniforms.
    Unobserved outstanding holds start empty at the incident boundary in every arm.
    """
    rng = np.random.default_rng(seed)
    arms = len(scenarios)
    x = np.tile(initial, (arms, replicas, 1))
    alive = np.ones((arms, replicas), bool)
    holds = np.zeros((replicas, 3), int)
    settings = np.zeros((replicas, 3))
    for t in range(horizon):
        n = minute + t
        noise = np.tile(rng.normal(size=(replicas, len(SENSORS))), (arms, 1))
        nxt = evolve(x.reshape(-1, len(SENSORS)), n, n >= shift_at, noise).reshape(x.shape)
        for j in range(3):
            new = rng.random(replicas) < 0.032
            holds[new, j] = rng.integers(8, 30, new.sum())
            settings[new, j] = rng.uniform(0.15, 0.85, new.sum())
            active = holds[:, j] > 0
            nxt[:, active, 1 + j] = settings[active, j]
        holds = np.maximum(holds - 1, 0)
        nxt[:, rng.random(replicas) < 0.055, 6] *= 0.48
        nxt[:, rng.random(replicas) < 0.0013, 5] = 0.18
        for a, scenario in enumerate(scenarios):
            for lever, value in scenario.items():
                if lever == "damper":
                    nxt[a, :, 6] *= 0.48
                else:
                    nxt[a, :, LEVEL[lever]] = value
        x = nxt
        alive &= rng.random(replicas)[None, :] >= hazard(x[:, :, 5])
    return 1 - alive.mean(axis=1)
