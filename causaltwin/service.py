"""Local operator API. The stored twin contains numeric parameters and LightGBM text only."""

from pathlib import Path
from functools import lru_cache
from contextlib import closing
from typing import Literal
import hashlib, json, sqlite3, os, urllib.request
from uuid import UUID
from datetime import datetime, timezone
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .evidence import Search
from .twin import Twin, choose

WEB = Path(__file__).parent / "web"
DEFAULT = Path(__file__).resolve().parents[1] / "demo"


class WhatIf(BaseModel):
    incident: str
    settings: dict[str, float]


class ScoreRequest(BaseModel):
    history: list[dict[str, float]] = Field(min_length=1, max_length=25000)


class Feedback(BaseModel):
    incident: str
    action: str
    verdict: Literal["accepted", "declined", "observed"]
    note: str = Field(default="", max_length=500)
    request_id: UUID


def grounded_facts(report, inc, decision):
    row = next(r for r in inc["actions"] if r["id"] == decision["candidate"])
    concept = f"incidents/{inc['id']}.md"
    act = f"interventions/{inc['id']}.md"
    facts = [
        dict(
            text=f"The detector estimated {inc['alert']:.1%} risk over the next {report['horizon']} steps.",
            source=concept,
        ),
        dict(
            text=f"{row['name']} changes predicted risk from {inc['actions'][0]['risk']:.1%} to {row['risk']:.1%} at cost {row['cost']:.2f}.",
            source=act,
        ),
    ]
    if row["interval"]:
        facts.append(
            dict(
                text=f"The estimated reduction ranges from {row['interval'][0] * 100:.1f} to {row['interval'][1] * 100:.1f} percentage points.",
                source=act,
            )
        )
    for e in report["graph"]["edges"]:
        if e["target"] == "failure":
            facts.append(
                dict(
                    text=f"{e['source'].capitalize()} passed the failure-edge gate with W = {e['w']:.2f}.",
                    source=f"edges/{e['source']}__failure.md",
                )
            )
    facts.append(
        dict(text=decision["reason"] or "This candidate clears the uncertainty check.", source=act)
    )
    return facts


def explain(facts):
    # Optional LLM can order approved sentences. Invalid IDs or provider errors fall back locally.
    key = os.environ.get("CAUSALTWIN_LLM_KEY")
    model = os.environ.get("CAUSALTWIN_LLM_MODEL")
    if not (key and model):
        return {"mode": "local evidence", "facts": facts}
    url = os.environ.get("CAUSALTWIN_LLM_URL", "https://api.openai.com/v1/chat/completions")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Order these evidence sentences. Return only a JSON array containing every integer index exactly once, starting at zero.",
            },
            {"role": "user", "content": json.dumps([f["text"] for f in facts])},
        ],
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=12) as res:
            answer = json.load(res)
        order = json.loads(answer["choices"][0]["message"]["content"])
        if (
            not isinstance(order, list)
            or not all(type(i) is int for i in order)
            or sorted(order) != list(range(len(facts)))
        ):
            raise ValueError()
        return {"mode": "model-ordered evidence", "facts": [facts[i] for i in order]}
    except (ValueError, KeyError, IndexError, TypeError, OSError):
        return {"mode": "local evidence (provider fallback)", "facts": facts}


def create_app(run=DEFAULT, feedback_db=None):
    run = Path(run)
    data = (run / "report.json").read_bytes()
    report = json.loads(data)
    run_id = hashlib.sha256(data).hexdigest()
    db = Path(feedback_db or run / "feedback.sqlite3")
    from threading import Lock

    prediction_lock = Lock()
    cases = {i["id"]: i for i in report["incidents"]}
    from .presentation import incident_view, workspace_view
    from fastapi.responses import Response
    from fastapi.middleware.gzip import GZipMiddleware

    @lru_cache(maxsize=1)
    def knowledge():
        return Search(run / "okf")

    workspace_bytes = json.dumps(workspace_view(report), separators=(",", ":")).encode()


    @lru_cache(maxsize=1)
    def twin():
        return Twin(json.loads((run / "twin.json").read_text(encoding="utf-8")))

    def case(incident):
        if incident not in cases:
            raise HTTPException(404, "Unknown incident")
        return cases[incident]

    def connect():
        conn = sqlite3.connect(db, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS feedback(run TEXT, id TEXT, incident TEXT, action TEXT, verdict TEXT, note TEXT, at TEXT, PRIMARY KEY(run,id))"
        )
        return conn

    app = FastAPI(title="CausalTwin", version="1.0.0")

    app.add_middleware(GZipMiddleware, minimum_size=1400, compresslevel=4)

    @app.get("/api/workspace")
    def workspace():
        return Response(workspace_bytes, media_type="application/json")

    @app.get("/api/incidents/{incident}")
    def selected_incident(incident: str):
        return incident_view(case(incident))

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/api/report")
    def full_report():
        return report

    @app.get("/api/health")
    def health():
        return {"status": "ready", "run": run_id[:12]}

    @app.get("/api/graph")
    def graph():
        return report["graph"]

    @app.get("/api/alerts")
    def alerts():
        return json.loads((run / "alerts.json").read_text(encoding="utf-8"))

    @lru_cache(maxsize=1)
    def scorer():
        from .scoring import Scorer

        return Scorer(json.loads((run / "detector.json").read_text(encoding="utf-8")))

    @app.post("/api/score")
    def score(body: ScoreRequest):
        try:
            with prediction_lock:
                return scorer().score(body.history)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/incidents")
    def incidents():
        return [
            {k: i[k] for k in ["id", "machine", "minute", "alert", "alert_fired"]}
            for i in cases.values()
        ]

    @app.get("/api/recommend/{incident}")
    def recommend(
        incident: str,
        budget: float = Query(3, ge=0, le=100),
        target: float = Query(0.4, gt=0, le=1),
    ):
        i = case(incident)
        return choose(i["actions"], budget, target, report["band"], report["ambiguous"])

    @app.post("/whatif")
    @app.post("/api/whatif")
    def whatif(body: WhatIf):
        i = case(body.incident)
        settings = body.settings
        cost = 0.0
        for n, v in settings.items():
            if not np.isfinite(v):
                raise HTTPException(422, "Settings must be finite")
            if n == "damper" and "damper" in report["variables"] and v == 1:
                cost += 0.3
                continue
            if n not in report["support"]:
                raise HTTPException(422, f"Unknown actionable lever: {n}")
            lo, hi = report["support"][n]
            if not lo <= v <= hi:
                raise HTTPException(422, f"{n} is outside [{lo:.3f}, {hi:.3f}]")
            cost += report["levers"][n][1] * abs(v - i["current"][n]) / report["scales"][n]
        saved = next((r for r in i["actions"] if r["settings"] == settings), None)
        if saved:
            return dict(
                **saved,
                incident=i["id"],
                source="calibrated menu" if saved["interval"] else "stored menu",
            )
        with prediction_lock:
            risk = twin().roll(
                i["state"],
                i["minute"],
                [{}, settings],
                report["horizon"],
                report["replicas"],
                i["seed"],
            )
        return dict(
            incident=i["id"],
            risk=float(risk[1]),
            gain=float(risk[0] - risk[1]),
            cost=float(cost),
            path=all(n in report["graph"]["ancestors"] for n in settings),
            interval=None,
            source="custom scenario outside calibrated menu",
            settings=settings,
        )

    @app.get("/api/evidence")
    def search(q: str = Query(min_length=1, max_length=250)):
        return knowledge().query(q)

    @app.get("/api/concept")
    def concept(path: str):
        if path not in knowledge().docs:
            raise HTTPException(404, "Unknown evidence file")
        return {"path": path, "markdown": knowledge().docs[path]}

    @app.get("/api/explanation/{incident}")
    def explanation(
        incident: str,
        budget: float = Query(3, ge=0, le=100),
        target: float = Query(0.4, gt=0, le=1),
    ):
        i = case(incident)
        return explain(grounded_facts(report, i, recommend(incident, budget, target)))

    @app.get("/api/drift")
    def drift():
        return report["drift"]

    @app.post("/api/feedback")
    def write(body: Feedback):
        i = case(body.incident)
        if body.action not in [r["id"] for r in i["actions"]]:
            raise HTTPException(422, "Unknown action")
        row = (run_id, str(body.request_id), body.incident, body.action, body.verdict, body.note)
        with closing(connect()) as c, c:
            c.execute(
                "INSERT OR IGNORE INTO feedback VALUES(?,?,?,?,?,?,?)",
                row + (datetime.now(timezone.utc).isoformat(),),
            )
            stored = c.execute("SELECT * FROM feedback WHERE run=? AND id=?", row[:2]).fetchone()
            if tuple(stored)[:6] != row:
                raise HTTPException(409, "Request ID already used for different feedback")
        return {"saved": True, "id": str(body.request_id)}

    @app.get("/api/feedback/{incident}")
    def feedback(incident: str):
        case(incident)
        with closing(connect()) as c:
            return [
                dict(row)
                for row in c.execute(
                    "SELECT at,action,verdict,note FROM feedback WHERE run=? AND incident=? ORDER BY at DESC",
                    (run_id, incident),
                )
            ]

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
