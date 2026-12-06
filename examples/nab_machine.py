"""Run the public NAB machine temperature trace. The raw upstream data is fetched on demand."""

from pathlib import Path
import argparse, hashlib, io, sys, urllib.request
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltwin.core import align
from causaltwin.pipeline import build

DATA = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv"
LABELS = [
    "2013-12-11 06:00:00",
    "2013-12-16 17:25:00",
    "2014-01-28 13:55:00",
    "2014-02-08 14:30:00",
]
CONFIG = {
    "name": "NAB industrial machine temperature",
    "sensors": ["temperature"],
    "events": [],
    "levers": {},
    "roles": {},
    "frequency": "5min",
    "horizon": 24,
}


def run(csv, dest):
    raw = Path(csv).read_bytes() if csv else urllib.request.urlopen(DATA, timeout=35).read()
    digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if digest != "7ac97fb6ef587efaf8770bfe7346e077da58ceb7":
        raise ValueError(
            "The upstream data revision changed. Verify the new blob and its label file first."
        )
    readings = (
        pd.read_csv(io.BytesIO(raw))
        .rename(columns={"timestamp": "time", "value": "temperature"})
        .assign(machine="NAB-01")
    )
    events = pd.DataFrame({"machine": "NAB-01", "time": LABELS, "type": "failure"})
    frame = align(readings, events, CONFIG["sensors"], [], "5min", 2)
    return build(dest, source=frame, config=CONFIG, case_count=3, replicas=100)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--out", default="runs/nab")
    a = p.parse_args()
    run(a.csv, a.out)
