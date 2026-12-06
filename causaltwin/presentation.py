"""Browser projections of a fitted report. The full API keeps its scientific fields."""
def incident_view(incident):
    keys = ("id", "machine", "minute", "alert", "decision", "actions", "current", "traces")
    return {key: incident[key] for key in keys}


def workspace_view(report):
    compact = dict(report)
    compact["graph"] = {k: v for k, v in report["graph"].items() if k != "scores"}
    current = next((i for i in report["incidents"] if not i["decision"]["abstained"]), None)
    if current is None and report["incidents"]:
        current = report["incidents"][0]
    compact["incidents"] = [
        incident_view(i) if i is current else {k: i[k] for k in ("id", "machine", "minute", "decision")}
        for i in report["incidents"]
    ]
    return compact
