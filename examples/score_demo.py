"""With the default local server running, score one full machine history."""

from pathlib import Path
import json, sys, urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltwin import plant


def main():
    origin = "http://127.0.0.1:8000"
    with urllib.request.urlopen(origin + "/api/report", timeout=5) as response:
        r = json.load(response)
    if not r["synthetic"] or r["ambiguous"]:
        raise ValueError("Use the regular synthetic demo for this example.")
    i = r["incidents"][0]
    f = plant.generate(r["seed"], r["machines"], r["steps"])
    mask = (f.machine == i["machine"]) & (f.minute <= i["minute"])
    data = json.dumps(
        {"history": f.loc[mask, ["minute"] + plant.SENSORS + plant.EVENTS].to_dict("records")}
    ).encode()
    req = urllib.request.Request(
        origin + "/api/score", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        score = json.load(response)
    print(json.dumps(score, indent=2))
    assert abs(score["risk"] - i["alert"]) < 1e-8


if __name__ == "__main__":
    main()
