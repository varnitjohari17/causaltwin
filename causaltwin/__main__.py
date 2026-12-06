import argparse, os, json
from pathlib import Path


def main():
    for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[k] = "1"
    p = argparse.ArgumentParser(prog="python -m causaltwin")
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="start the local dashboard and JSON API")
    serve.add_argument("--run", type=Path, default=Path(__file__).resolve().parents[1] / "demo")
    serve.add_argument("--port", type=int, default=8000)
    for cmd in ["train", "benchmark", "export-data", "stress"]:
        a = sub.add_parser(cmd)
        a.add_argument("--out", type=Path, required=True)
        a.add_argument("--seed", type=int, default=7)
        a.add_argument("--machines", type=int, default=6)
        a.add_argument("--steps", type=int, default=3200)
        if cmd != "export-data":
            a.add_argument("--replicas", type=int, default=100)
            a.add_argument("--oracle-replicas", type=int, default=300)
            a.add_argument("--cases", type=int, default=5)
        if cmd == "benchmark":
            a.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    a = sub.add_parser("import-csv")
    for k in ["telemetry", "events", "config", "out"]:
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--priors", type=Path)
    a.add_argument(
        "--calibration-errors",
        type=Path,
        help="Independent per-incident maximum absolute risk-effect errors as a JSON array.",
    )
    a = sub.add_parser("watch", help="refresh a run when local CSV inputs or verdicts change")
    for k in ["telemetry", "events", "config", "out"]:
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--priors", type=Path)
    a.add_argument("--interval", type=int, default=60)
    a.add_argument("--once", action="store_true")
    a = sub.add_parser("check")
    a.add_argument("--run", type=Path, default=Path("demo"))
    a = sub.add_parser("preview")
    a.add_argument("--run", type=Path, default=Path("demo"))
    a.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "watch":
        from .watch import monitor

        if a.interval < 1:
            p.error("Polling interval must be positive.")
        monitor(a.out, a.telemetry, a.events, a.config, a.priors, a.interval, a.once)
        return
    if a.command == "serve":
        import uvicorn
        from .service import create_app
        from .watch import watched_app

        app = watched_app(a.run) if (a.run / "current.json").is_file() else create_app(a.run)
        uvicorn.run(app, host="127.0.0.1", port=a.port)
        return
    if a.command == "check":
        from .evidence import validate
        from .twin import Twin

        validate(a.run / "okf")
        Twin(json.loads((a.run / "twin.json").read_text(encoding="utf-8")))
        print("Evidence links, metadata and twin model load correctly.")
        return
    if a.command == "preview":
        from .preview import export

        export(a.run, a.out)
        return
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty output directory to preserve previous run evidence.")
    if a.command == "export-data":
        from .contracts import export_synthetic

        export_synthetic(a.out, a.seed, a.machines, a.steps)
        return
    from .pipeline import build, save
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if a.command == "import-csv":
            from .contracts import load_inputs
            import math

            frame, cfg = load_inputs(a.telemetry, a.events, a.config, a.priors)
            err = (
                json.loads(a.calibration_errors.read_text(encoding="utf-8"))
                if a.calibration_errors
                else None
            )
            if err is not None and (
                not isinstance(err, list)
                or not all(
                    type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 2 for v in err
                )
            ):
                p.error("Calibration errors must be finite absolute probability-effect errors.")
            build(a.out, source=frame, config=cfg, cal_errors=err)
            return
        if a.machines < 1 or a.steps < 1200 or min(a.replicas, a.oracle_replicas, a.cases) < 1:
            p.error("Use at least 1 machine, 1,200 steps and positive replica and incident counts.")
        if a.command == "benchmark":
            from statistics import mean

            summary = []
            for seed in a.seeds:
                r = build(
                    a.out / f"seed-{seed}",
                    seed,
                    a.machines,
                    a.steps,
                    a.replicas,
                    a.oracle_replicas,
                    a.cases,
                )
                summary.append(dict(seed=seed, metrics=r["metrics"], band=r["band"]))
            save(
                a.out / "summary.json",
                dict(
                    seeds=summary,
                    mean_precision=mean(
                        s["metrics"]["discovery"]["decoy_gate"]["precision"] for s in summary
                    ),
                    mean_recall=mean(
                        s["metrics"]["discovery"]["decoy_gate"]["recall"] for s in summary
                    ),
                ),
            )
        else:
            build(
                a.out,
                a.seed,
                a.machines,
                a.steps,
                a.replicas,
                a.oracle_replicas,
                a.cases,
                a.command == "stress",
            )


if __name__ == "__main__":
    main()
