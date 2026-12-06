"""Portable detector inference from a single machine's causal history."""

import numpy as np
import pandas as pd
from lightgbm import Booster
from scipy.special import expit
from .core import sensor_features, EventView
from .detector import Detector


def serialize(detector, sensors, events, frame, y, fit_end, horizon):
    idx = (frame.minute.to_numpy() < fit_end - horizon) & np.isfinite(y)
    ev = EventView().fit(detector.counts[idx], y[idx])
    platt = detector.platt
    return {
        "sensors": sensors,
        "events": events,
        "ancestors": detector.ancestor_names,
        "trees": [
            m if isinstance(m, float) else m.booster_.model_to_string() for m in detector.models
        ],
        "idf": ev.idf.tolist(),
        "centroid": ev.centroid.tolist(),
        "components": ev.svd.components_.tolist() if ev.svd is not None else None,
        "refs": [a.tolist() for a in detector.refs],
        "platt": None
        if isinstance(platt, float)
        else [float(platt.intercept_[0]), float(platt.coef_[0, 0])],
        "horizon": horizon,
    }


class Scorer:
    def __init__(self, spec):
        self.spec = spec
        self.models = [Booster(model_str=t) if isinstance(t, str) else t for t in spec["trees"]]
        self.refs = [np.array(x) for x in spec["refs"]]

    def score(self, history):
        s = self.spec
        names = s["sensors"] + s["events"]
        frame = pd.DataFrame(history)
        if not len(frame) or set(frame.columns) != {"minute", *names}:
            raise ValueError("Provide minute and every configured sensor and event in each row.")
        if not np.isfinite(frame[["minute"] + names].to_numpy(dtype=float)).all():
            raise ValueError("History contains missing or non-finite values.")
        t = frame.minute.to_numpy()
        if np.any(t != np.floor(t)) or np.any(np.diff(t) != 1):
            raise ValueError("Steps must be consecutive integers for a single machine.")
        for e in s["events"]:
            v = frame[e].to_numpy()
            if np.any(v < 0) or np.any(v != np.floor(v)):
                raise ValueError("Event counts must be nonnegative integers.")
        frame["machine"] = "live"
        blocks = sensor_features(frame, s["sensors"])
        detector = Detector(frame, blocks, s["sensors"], s["events"], s["ancestors"], 0)
        ev = EventView()
        ev.idf = np.array(s["idf"])
        ev.centroid = np.array(s["centroid"])

        class Projection:
            def transform(self, X):
                return X @ np.array(s["components"]).T

        ev.svd = Projection() if s["components"] is not None else None
        views = detector.views(ev)
        p = np.array(
            [
                m.predict(x[-1:], num_threads=1)[0] if isinstance(m, Booster) else m
                for m, x in zip(self.models, views)
            ]
        )
        rank = np.mean(
            [np.searchsorted(ref, v, side="right") / len(ref) for v, ref in zip(p, self.refs)]
        )
        prob = float(
            np.mean(p) if s["platt"] is None else expit(s["platt"][0] + s["platt"][1] * rank)
        )
        return dict(
            risk=prob,
            alert=prob >= 0.30,
            horizon=s["horizon"],
            view_scores=p.tolist(),
            history_steps=len(frame),
        )
