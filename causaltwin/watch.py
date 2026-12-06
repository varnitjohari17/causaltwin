"""Periodically consume changed local CSV inputs and publish a versioned, atomic run."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json, os, sqlite3, tempfile, time
from pathlib import Path
from .contracts import load_inputs
from .pipeline import build
from .evidence import validate


def fingerprint(files):
    digest = sha256()
    for file in files:
        digest.update(str(file.name).encode() + b"\0")
        with file.open("rb") as stream:
            for piece in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(piece)
    return digest.hexdigest()


def _cycle(folder, telemetry, events, config, priors=None):
    """Publish on changed inputs, elapsed review deadline or new recorded verdicts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = list(map(Path, (telemetry, events, config)))
    if priors:
        paths += sorted(Path(priors).rglob("*.md"))
    marker = folder / "current.json"
    prior = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    signature = fingerprint(paths)
    feedback = 0
    db = folder / prior.get("directory", "") / "feedback.sqlite3"
    if db.exists():
        with closing(sqlite3.connect(db)) as conn:
            feedback = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    now = datetime.now(timezone.utc)
    reasons = []
    if prior.get("fingerprint") != signature:
        reasons.append("new or changed observations or priors")
    if prior and date.fromisoformat(prior["review_after"]) <= now.date():
        reasons.append("evidence review deadline")
    if feedback:
        reasons.append("new operator verdicts")
    if not reasons:
        return prior, False
    with tempfile.TemporaryDirectory(dir=folder, prefix=".building-") as stage:
        f, cfg = load_inputs(*paths[:3], priors)
        if fingerprint(paths) != signature:
            raise ValueError("Input files changed while being read; retry with a stable snapshot.")
        output = Path(stage) / "run"
        build(output, source=f, config=cfg)
        validate(output / "okf")
        identifier = now.strftime("run-%Y%m%dT%H%M%S%fZ")
        info = dict(
            directory=identifier,
            previous=prior.get("directory"),
            fingerprint=signature,
            review_after=(now + timedelta(days=30)).date().isoformat(),
            triggers=reasons,
            previous_verdicts=feedback,
        )
        (output / "revision.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        output.rename(folder / identifier)
        pending = Path(stage) / "current.json"
        pending.write_text(json.dumps(info, indent=2), encoding="utf-8")
        os.replace(pending, marker)
    return info, True


def cycle(folder, telemetry, events, config, priors=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "monitor.sqlite3", timeout=10)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        return _cycle(folder, telemetry, events, config, priors)


def watched_app(folder):
    """Resolve one complete run per request, including during an atomic publication."""
    from .service import create_app

    cache = {}

    async def app(scope, receive, send):
        current = json.loads((Path(folder) / "current.json").read_text(encoding="utf-8"))[
            "directory"
        ]
        if current not in cache:
            fresh = create_app(Path(folder) / current)
            cache.clear()
            cache[current] = fresh
        selected = cache[current]
        await selected(scope, receive, send)

    return app


def monitor(folder, telemetry, events, config, priors, interval, once):
    while True:
        try:
            run, changed = cycle(folder, telemetry, events, config, priors)
            if changed:
                print("Published", run["directory"], "—", ", ".join(run["triggers"]), flush=True)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if once:
                raise
            print("Monitoring inputs:", exc, flush=True)
        if once:
            return
        time.sleep(interval)
