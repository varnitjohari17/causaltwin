# CausalTwin

CausalTwin investigates machine-failure alerts. It learns which sensor relationships survive a decoy test, simulates sustained interventions and shows how much confidence to place in a proposed action. The project includes trained models, a local FastAPI application, a browser dashboard, a reproducible experiment suite and two datasets' completed results.

## Open the demo

Double-click **CausalTwin.html** for the offline dashboard. Start with machine **M-01 at step 3,050**. Open **Causal graph** and select **wear**, then open **What-if lab**. Compare the RPM and lubricant intervention with the vibration damper. Change the cost budget to zero to see the selection rule abstain. On the telemetry chart, choose a 30-, 90- or 180-step window and use the arrow keys to inspect individual readings. The what-if table filters by intervention name as you type.

The offline file includes the measured scenario table and evidence files. The Python server adds custom Monte Carlo scenarios, live telemetry scoring, full linked TF-IDF search and a persistent SQLite operator log. An 81-second narrated demonstration is in [docs/walkthrough.mp4](docs/walkthrough.mp4).

## Run the full app

Use Python 3.11 or 3.12. Open a terminal in the extracted **CausalTwin** folder. The demo models are already fitted.

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m causaltwin serve
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m causaltwin serve
```

Open [the dashboard](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs). Stop the server with Ctrl+C. Use `--port 8001` if that port is occupied. On macOS, a LightGBM import error naming `libomp.dylib` requires the OpenMP runtime. Homebrew users can install it with `brew install libomp`.

Commands below use `python` from the active virtual environment. You can also use the full interpreter path shown above.

## What the included demo measured

This run used 6 machines, 3,200 one-minute steps per machine and 145 simulated failures. Five held-out incident snapshots each have up to 44 scenarios, including the baseline. Every scenario uses 100 learned-twin rollouts and 300 oracle replays.

| Demo result | Measured value |
|---|---:|
| Direct parent of failure | Wear |
| Scored graph precision / recall | 1.000 / 0.857 |
| Held-out four-view detector PR-AUC / event prevalence | 0.560 / 0.458 |
| Mean oracle risk reduction of the budget-optimized candidate | 29.9 percentage points |
| Mean oracle reduction of the best affordable oracle action | 34.3 percentage points |
| Operational recommendations after the uncertainty check | 1 of 5 |
| Oracle effect of the damper at all five incidents | 0 percentage points |

The budget comparison evaluates the candidates **before** abstention. The four-view detector ranked events better than the single-view detector in this run, but its Brier score was worse. At M-01/3050, the twin estimated a 44.2-point gain, with an 80% interval of 1.5 to 86.9 points. The independent simulator estimated a 78.7-point gain. Simulator outcomes are available only for synthetic runs.

The implementation was built from the architecture document. Its plant equations, incident selection and measurements are independent. See [the evaluation report](docs/EVALUATION.md) for the three-seed experiment, the hidden-state stress test and the real trace.

## Workflows

| Task | Command |
|---|---|
| Refit the small synthetic demo | `python -m causaltwin train --out runs/my-demo` |
| Open a fitted run | `python -m causaltwin serve --run runs/my-demo` |
| Export a portable offline replay | `python -m causaltwin preview --run runs/my-demo --out replay.html` |
| Validate evidence paths and load the twin | `python -m causaltwin check --run runs/my-demo` |
| Reproduce the larger three-seed experiment | `python -m causaltwin benchmark --out runs/full --seeds 1 2 3 --machines 8 --steps 14000 --cases 12` |
| Run the hidden-wear-proxy experiment | `python -m causaltwin stress --out runs/hidden` |
| Export example telemetry, event log and plant configuration | `python -m causaltwin export-data --out inputs` |
| Train from those CSVs | `python -m causaltwin import-csv --telemetry inputs/telemetry.csv --events inputs/events.csv --config inputs/plant.json --out runs/imported` |
| Start a local update loop | `python -m causaltwin watch --telemetry inputs/telemetry.csv --events inputs/events.csv --config inputs/plant.json --out runs/stream --interval 60` |
| View the latest published update | `python -m causaltwin serve --run runs/stream` |
| Open the completed real-data run | `python -m causaltwin serve --run examples/nab_run` |
| Rebuild the real-data run from the pinned upstream file | `python examples/nab_machine.py --out runs/nab` |

Use a fresh output directory for each training command. `watch` publishes complete numbered-by-time revisions and switches the current pointer atomically. Supply `--once` to process a single update. Each cycle checks for changed telemetry, events, config or priors, newly logged verdicts and the evidence review deadline. Feedback requests trigger reassessment. Measured outcomes must enter the event log to supply training labels. An operator's acceptance is a decision record.

## Data and API contracts

The telemetry CSV has a **time**, a **machine** and one column per sensor. The event CSV has **time**, **machine** and **type**. All inputs are local. Partial sensor rows are supported. Measurements are as-of joined per sensor and machine. The configured maximum gap splits long outages into separate sequences. Incoming data should use a common timezone or explicit UTC offsets. The example generator writes UTC timestamps.

The JSON config declares sensor and event names, cadence, prediction horizon, lever directions and cost weights. A `failure` event supplies the endpoint. Use lowercase identifiers. At least one long sequence must span the chronological train, calibration and test partitions. The real-data adapter uses the endpoint field for a documented NAB anomaly; see its interpretation in the evaluation report.

Use `--priors prior_bundle` to load Markdown/YAML roles and lever costs from the bundle's variables directory. Independent calibration evidence can be supplied with `--calibration-errors errors.json`, a JSON array with one externally verified **maximum absolute effect error across a whole action menu per calibration incident**. Without this evidence, imported runs abstain from issuing a recommendation.

| Endpoint | Use |
|---|---|
| GET /api/alerts | Threshold-crossing ledger for held-out telemetry |
| GET /api/incidents | Selected, replayable incident snapshots with the alert flag |
| POST /api/score | Score a consecutive, single-machine history with the trained four-view detector |
| GET /api/graph | Edges, normalized real-minus-decoy scores, thresholds and actuation audit |
| GET /api/recommend/{incident} | Set budget and relative reduction target as query parameters |
| POST /whatif or /api/whatif | Replay absolute lever setpoints from a stored incident |
| GET /api/explanation/{incident} | Evidence-linked statements for a selected policy |
| GET /api/evidence and /api/concept | Search and open the knowledge bundle |
| GET /api/drift | Fresh-window graph, calibration changes, transition residual checks and edge lifecycle |
| POST /api/feedback | Append an idempotent operator verdict |
| GET /api/feedback/{incident} | Read the selected incident's verdict history |

Example custom request for the included demo:

```json
{"incident":"M-01-3050","settings":{"rpm":0.41,"lube":0.65}}
```

For live scoring, send `{"history":[...]}`. Every row contains `minute`, all sensor values and all event counts listed by the run. Send the observed sequence from its start to reproduce the batch EWMAs exactly. Short histories initialize lag and EWMA state at the first supplied reading. The API example utility builds a valid request and checks the result against an incident.

```sh
python examples/score_demo.py
```

## Code map

| File | Responsibility |
|---|---|
| causaltwin/plant.py | Synthetic fleet, resets, regime shift, hidden-proxy stressor and ground-truth intervention replay |
| causaltwin/core.py | Causal time alignment, lag/EWMA features, backward/forward event views, conditional decoys, pooled gate and graph orientation |
| causaltwin/detector.py and scoring.py | Four LightGBM views, expanding-window out-of-fold stacking, rank ensemble, calibration, delayed-label evaluation and portable inference |
| causaltwin/twin.py | Ridge plus boosted-residual transitions, 20-step hazard, common-noise rollouts, support checks, costs and selection |
| causaltwin/evidence.py | Cluster-aware actuation audit, knowledge files, forward/back-link retrieval and lifecycle comparison |
| causaltwin/pipeline.py | Chronological splits, training, conformal effects, held-out scoring and oracle verification |
| causaltwin/watch.py | Revision publication, file-change, feedback and review-date triggers |
| causaltwin/service.py and web/ | Local API, grounded explanations, operator UI and feedback |
| demo/ | Portable detector and twin, scored incidents, alerts, shadow twin and OKF bundle |
| examples/nab_run/ | Independently fitted real trace, scores and evidence |
| tests/ | Regression tests covering leakage, inference, negative control, API behavior and persistence |

## Grounded language output

Explanations run locally by default. To let an OpenAI-compatible chat-completions provider order the evidence sentences, set `CAUSALTWIN_LLM_KEY` and `CAUSALTWIN_LLM_MODEL` on the server. Optionally set `CAUSALTWIN_LLM_URL`. Enabling it sends the approved sentences for the selected incident to that provider. The server accepts only a permutation of fact indices. Every displayed number and citation comes from the local run. Provider failure falls back to the local ordering. The external provider path was tested with mocked responses.

## Verification

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m causaltwin check --run demo
python -c "from okflib import Bundle; print(Bundle.load('demo/okf', strict=True).validate().issues)"
```

See [model notes](docs/METHODS.md) for the assumptions behind each result. The console binds to the loopback interface and records operator decisions locally. It has no machine actuation connection.
