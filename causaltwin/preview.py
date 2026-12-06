"""Create a self-contained offline operator replay from any completed run."""

from pathlib import Path
import json


def export(run, out):
    run = Path(run)
    web = Path(__file__).parent / "web"
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    docs = {
        p.relative_to(run / "okf").as_posix(): p.read_text(encoding="utf-8")
        for p in sorted((run / "okf").rglob("*.md"))
    }
    data = json.dumps(dict(report=report, docs=docs), ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = (
        (web / "index.html")
        .read_text(encoding="utf-8")
        .replace(
            '<link rel="stylesheet" href="/static/style.css">',
            "<style>" + (web / "style.css").read_text(encoding="utf-8") + "</style>",
        )
        .replace(
            '<script src="/static/app.js" defer></script>',
            "<script>window.CT_BUNDLE="
            + data
            + ";</script><script>"
            + (web / "app.js").read_text(encoding="utf-8")
            + "</script>",
        )
    )
    Path(out).write_text(page, encoding="utf-8")
