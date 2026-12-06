"""Four boosted views, chronological stacking, Platt calibration, delayed-label replay."""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from .core import season, EventView, event_counts


def measures(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)) if np.any(y) else None,
        "brier": float(brier_score_loss(y, p)),
        "prevalence": float(np.mean(y)),
        "rows": int(len(y)),
    }


def calibrator(X, y):
    if len(np.unique(y)) < 2:
        return float(np.mean(y)) if len(y) else 0.0
    return LogisticRegression(C=4, max_iter=500).fit(X, y)


def prob(model, X):
    if isinstance(model, float):
        return np.full(len(X), model)
    if hasattr(model, "booster_"):
        return model.booster_.predict(X, num_threads=1)
    return model.predict_proba(X)[:, 1]


class Detector:
    def __init__(self, frame, blocks, sensors, events, ancestors, seed):
        self.blocks = blocks
        self.sensors = sensors
        self.seed = seed
        self.ancestor_names = [s for s in sensors if s in ancestors]
        self.seasons = season(frame.minute)
        self.counts = event_counts(frame, events, 60) if events else np.zeros((len(frame), 1))
        self.other_counts = (
            np.column_stack([event_counts(frame, events, w) for w in [10, 300]])
            if events
            else self.counts
        )

    def views(self, event_view):
        c = event_view.transform(self.counts)
        s = self.seasons
        raw = np.column_stack([self.blocks[k] for k in self.sensors])
        ancestor = np.column_stack([s] + [self.blocks[k] for k in self.ancestor_names])
        dyn = np.column_stack(
            [s]
            + [
                np.column_stack([b[:, 0] - b[:, 3], b[:, 4] - b[:, 6], b[:, 0] - b[:, 5]])
                for k, b in self.blocks.items()
                if k in self.sensors
            ]
        )
        return [
            np.column_stack([raw, c, self.other_counts, s]),
            ancestor,
            np.column_stack([self.counts, self.other_counts, c, s]),
            dyn,
        ]

    def stage1(self, mask, y):
        ev = EventView().fit(self.counts[mask], y[mask])
        views = self.views(ev)
        models = []
        for x in views:
            model = float(y[mask].mean())
            if len(np.unique(y[mask])) > 1:
                model = LGBMClassifier(
                    n_estimators=60,
                    learning_rate=0.055,
                    num_leaves=11,
                    min_child_samples=32,
                    random_state=self.seed,
                    verbosity=-1,
                    n_jobs=1,
                    deterministic=True,
                    force_col_wise=True,
                ).fit(x[mask], y[mask])
            models.append(model)
        return views, models

    def fit(self, y, t, fit_end, cal_end, test_start, horizon, fold_ancestors=None):
        valid = np.isfinite(y)
        pairs = []
        for a, b in [(0.50, 0.74), (0.74, 1.0)]:
            train = (t < int(a * fit_end) - horizon) & valid
            hold = (t >= int(a * fit_end)) & (t < int(b * fit_end) - horizon) & valid
            if not train.any() or not hold.any():
                continue
            saved_names = self.ancestor_names
            if fold_ancestors:
                self.ancestor_names = [
                    s for s in self.sensors if s in fold_ancestors(int(a * fit_end))
                ]
            views, models = self.stage1(train, y)
            self.ancestor_names = saved_names
            P = np.column_stack([prob(m, v[hold]) for m, v in zip(models, views)])
            pairs.append((P, y[hold]))
        if not pairs:
            raise ValueError("More history is needed for time-blocked stacking.")
        oof = np.vstack([p[0] for p in pairs])
        oofy = np.concatenate([p[1] for p in pairs])
        self.refs = [np.sort(col) for col in oof.T]
        self.meta = calibrator(oof, oofy)
        self.views_, self.models = self.stage1((t < fit_end - horizon) & valid, y)
        self.base = np.column_stack([prob(m, v) for m, v in zip(self.models, self.views_)])

        def rankavg(x):
            return np.mean(
                [
                    np.searchsorted(ref, x[:, i], side="right") / len(ref)
                    for i, ref in enumerate(self.refs)
                ],
                axis=0,
            )

        raw = rankavg(self.base)
        cal = (t >= fit_end) & (t < cal_end - horizon) & valid
        if not cal.any():
            raise ValueError("Calibration block shorter than the label horizon.")
        self.platt = calibrator(raw[cal, None], y[cal])
        self.probs = (
            self.base.mean(axis=1)
            if isinstance(self.platt, float)
            else prob(self.platt, raw[:, None])
        )
        calibration_status = (
            "single-class calibration block: uncalibrated view average"
            if isinstance(self.platt, float)
            else "Platt on rank average"
        )
        test = (t >= test_start) & valid
        if not test.any():
            raise ValueError("Test block shorter than the label horizon.")
        self.metrics = {
            "calibration": calibration_status,
            "single_all": measures(y[test], self.base[test, 0]),
            "rank_average_calibrated": measures(y[test], self.probs[test]),
            "logistic_stack": measures(y[test], prob(self.meta, self.base[test])),
        }
        mid = int((t.max() + test_start) / 2)
        mature = (t >= test_start) & (t < mid - horizon) & valid
        later = (t >= mid) & valid
        if mature.any() and later.any():
            refreshed = calibrator(np.vstack([oof, self.base[mature]]), np.r_[oofy, y[mature]])
            self.metrics["delayed_pass"] = {
                "first": measures(y[later], prob(self.meta, self.base[later])),
                "refreshed": measures(y[later], prob(refreshed, self.base[later])),
                "matured_rows": int(mature.sum()),
            }
        return self

    def naive(self, index, actions):
        # Replace current observations in the all-features detector, freezing history.
        X = np.tile(self.views_[0][index], (len(actions), 1))
        for i, action in enumerate(actions):
            for n, v in action.items():
                if n == "damper" and "vibration" in self.sensors:
                    X[i, self.sensors.index("vibration") * 7] *= 0.48
                elif n in self.sensors:
                    X[i, self.sensors.index(n) * 7] = v
        return prob(self.models[0], X)
