"""Logged-actuation audit, knowledge provenance, linked retrieval and drift measures."""

from pathlib import Path
from datetime import datetime, timedelta, timezone
import re, posixpath
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from .core import future


def contrast(y, treat, cluster):
    """Difference in means and a cluster-robust uncertainty estimate."""
    if treat.sum() < 5 or (~treat).sum() < 5:
        return None
    a = y[treat].mean()
    b = y[~treat].mean()
    influence = np.where(treat, (y - a) / treat.sum(), -(y - b) / (~treat).sum())
    groups = np.unique(cluster, return_inverse=True)[1]
    totals = np.bincount(groups, weights=influence)
    if len(totals) < 3:
        return None
    se = np.sqrt(np.sum(totals**2) * len(totals) / (len(totals) - 1))
    return [float(a - b), float(a - b - 1.96 * se), float(a - b + 1.96 * se)]


def audit(frame, sensors, randomized_events, margin=0.07):
    results = []
    quarantine = set()
    y = future(frame, 20)
    valid = np.isfinite(y)
    cluster = (frame.machine.astype(str) + "/" + (frame.minute // 120).astype(str)).to_numpy()[
        valid
    ]
    for e in randomized_events:
        treat = frame[e].to_numpy()[valid] > 0
        out = contrast(y[valid], treat, cluster)
        if not out:
            continue
        equivalent = out[1] > -margin and out[2] < margin
        for s in sensors:
            delta = (frame.groupby("machine")[s].shift(-1) - frame[s]).to_numpy()[valid]
            result = contrast(delta, treat, cluster)
            if result is None:
                continue
            strong = (
                abs(result[0]) > 0.25 * max(float(frame[s].std()), 1e-8)
                and result[1] * result[2] > 0
            )
            if not strong:
                continue
            if equivalent:
                quarantine.add(s)
            results.append(
                dict(
                    actuation=e,
                    sensor=s,
                    delta=result,
                    endpoint_difference=out,
                    equivalent=bool(equivalent),
                    margin=margin,
                    treated=int(treat.sum()),
                    controls=int((~treat).sum()),
                )
            )
    return results, sorted(quarantine)


def edge_metrics(edges, truth, sensors):
    # Score sensor transitions, sensor->failure and damper->vibration. Setpoint event indicators have no magnitude.
    scored = {
        (e["source"], e["target"])
        for e in edges
        if e["source"] in sensors or e["source"] == "damper"
    }
    hit = len(scored & truth)
    return dict(
        precision=hit / len(scored) if scored else 0.0,
        recall=hit / len(truth),
        reported=len(scored),
        true_positive=hit,
        truth_count=len(truth),
        missed=[list(x) for x in sorted(truth - scored)],
        false_edges=[list(x) for x in sorted(scored - truth)],
    )


def drift_report(old, new, ref, recent, sensors, model=None, blocks=None):
    a = {(e["source"], e["target"]): e for e in old["edges"]}
    b = {(e["source"], e["target"]): e for e in new["edges"]}
    lifecycle = []
    for src, tgt in sorted(a.keys() | b.keys()):
        x = a.get((src, tgt))
        y = b.get((src, tgt))
        status = "decaying" if not y else "admitted" if not x else "retained"
        lifecycle.append(
            dict(
                source=src,
                target=tgt,
                status=status,
                old_w=x["w"] if x else None,
                new_w=y["w"] if y else None,
            )
        )
    shifts = {
        s: float((recent[s].mean() - ref[s].mean()) / max(ref[s].std(), 1e-8)) for s in sensors
    }
    return dict(
        lifecycle=lifecycle,
        standardized_shifts=shifts,
        reference_rows=len(ref),
        recent_rows=len(recent),
        reference_failure_rate=float(ref.failure.mean()),
        recent_failure_rate=float(recent.failure.mean()),
    )


def write_concept(path, meta, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
        + "---\n\n"
        + body
        + "\n",
        encoding="utf-8",
    )


def bundle(root, report):
    root = Path(root)
    stamp = datetime.now(timezone.utc)
    common = {
        "generated": {"by": "causaltwin/1.0", "at": stamp.isoformat()},
        "status": "stable",
        "stale_after": (stamp + timedelta(days=30)).date().isoformat(),
    }
    entries = []

    def add(path, kind, title, body, **values):
        descriptions = {
            "Variable": f"Recorded role of {title} in this run.",
            "Incident": f"Detector alert and intervention replay for {title}.",
            "Intervention": f"Risk, cost and effect evidence for {title}.",
            "Causal Edge": f"Discovery evidence for {title}.",
        }
        write_concept(
            root / path,
            dict(common, type=kind, title=title, description=descriptions[kind], **values),
            body,
        )
        entries.append((path, title))

    for name in report["variables"]:
        roles = [k for k, values in report.get("role_priors", {}).items() if name in values]
        meta = {"x-causaltwin-roles": roles} if roles else {}
        if name in report["levers"]:
            meta["x-causaltwin-lever"] = list(report["levers"][name])
        add(
            f"variables/{name}.md",
            "Variable",
            name,
            f"# {name}\n\nRole: {report['variables'][name]}.",
            **meta,
        )
    for e in report["graph"]["edges"]:
        a, b = e["source"], e["target"]
        add(
            f"edges/{a}__{b}.md",
            "Causal Edge",
            f"{a} → {b}",
            f"[{a}](../variables/{a}.md) predicts the next transition of [{b}](../variables/{b}.md). "
            f"Real-minus-decoy score {e['w']:.4f}, pooled threshold {e['threshold']:.4f}. Evidence: {e['evidence']}.",
            **(
                {
                    "verified": [
                        {"by": "process:randomized-actuation-audit", "at": stamp.isoformat()}
                    ]
                }
                if e["evidence"] == "logged randomized actuation"
                else {}
            ),
            **{
                "x-causaltwin-w": e["w"],
                "x-causaltwin-q": e["q"],
                "x-causaltwin-tier": e["evidence"],
                "x-causaltwin-lag": 1,
            },
        )
    for i in report["incidents"]:
        name = i["id"]
        sel = i["decision"]
        r = next(r for r in i["actions"] if r["id"] == sel["candidate"])
        p = f"interventions/{name}.md"
        base = i["actions"][0]["risk"]
        add(
            p,
            "Intervention",
            f"{i['machine']} action comparison",
            f"For [incident {name}](../incidents/{name}.md), baseline {base:.4f}, candidate {r['name']} risk {r['risk']:.4f}, "
            f"cost {r['cost']:.3f}. Effect interval {r['interval']}. Decision: {sel['reason'] or 'recommended'}.",
            **{
                "x-causaltwin-candidates": len(i["actions"]),
                "x-causaltwin-action-results": [
                    {k: r[k] for k in ("id", "name", "risk", "gain", "cost", "interval", "path")}
                    for r in i["actions"]
                ],
            },
        )
        add(
            f"incidents/{name}.md",
            "Incident",
            f"{i['machine']} at step {i['minute']}",
            f"Detector probability {i['alert']:.4f}. See the [action replay](../{p}) and [failure endpoint](../variables/failure.md).",
        )
    if report.get("drift"):
        for e in report["drift"]["lifecycle"]:
            a, b = e["source"], e["target"]
            p = f"revisions/{a}__{b}.md"
            add(
                p,
                "Causal Edge",
                f"Updated {a} → {b}",
                f"Latest-window comparison: previous W={e['old_w']}, refreshed W={e['new_w']}.",
                **{
                    "x-causaltwin-lifecycle": e["status"],
                    "status": "draft" if e["status"] == "decaying" else "stable",
                },
            )
            old = root / f"edges/{a}__{b}.md"
            if old.exists():
                _, front, body = old.read_text(encoding="utf-8").split("---", 2)
                meta = yaml.safe_load(front)
                meta["status"] = "deprecated"
                meta["superseded_by"] = "../" + p
                write_concept(old, meta, body.strip() + f"\n\n[Updated evidence](../{p}).")
    write_concept(
        root / "index.md",
        dict(
            title="CausalTwin evidence",
            okf_version="0.3",
            description="Evidence for a single machine-failure investigation and replay.",
        ),
        "# Evidence index\n\n" + "\n".join(f"- [{t}]({p})" for p, t in entries),
    )
    validate(root)


def validate(root):
    root = Path(root).resolve()
    for p in root.rglob("*.md"):
        _, meta, body = p.read_text(encoding="utf-8").split("---", 2)
        if p != root / "index.md" and not yaml.safe_load(meta).get("type"):
            raise ValueError(f"Missing type in {p.name}")
        for link in re.findall(r"\]\(([^)]+)\)", body):
            dst = (p.parent / link).resolve()
            if not dst.is_relative_to(root) or not dst.is_file():
                raise ValueError(f"Broken link in {p.name}: {link}")


class Search:
    def __init__(self, root):
        root = Path(root)
        self.docs = {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(root.rglob("*.md"))
        }
        self.paths = list(self.docs)
        self.links = [set() for _ in self.paths]
        vec = TfidfVectorizer(ngram_range=(1, 2))
        texts = []
        for i, (p, d) in enumerate(self.docs.items()):
            _, front, body = d.split("---", 2)
            texts.append(yaml.safe_load(front)["title"] + " " + body)
            for link in re.findall(r"\]\(([^)]+)\)", body):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(p), link))
                if target in self.docs:
                    j = self.paths.index(target)
                    self.links[i].add(j)
                    self.links[j].add(i)
        self.X = vec.fit_transform(texts)
        self.vec = vec

    def query(self, q, k=8):
        score = (self.X @ self.vec.transform([q]).T).toarray().ravel()
        expanded = score + np.array(
            [0.5 * max((score[j] for j in links), default=0.0) for links in self.links]
        )
        return [
            dict(path=self.paths[i], score=float(expanded[i]))
            for i in np.argsort(-expanded)[:k]
            if expanded[i] > 0
        ]
