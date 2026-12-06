import io, json, os, sqlite3, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from causaltwin.service import explain
from causaltwin.watch import cycle
from causaltwin.contracts import export_synthetic, load_inputs
from causaltwin.evidence import write_concept


class EvidenceAndUpdates(unittest.TestCase):
    def test_optional_provider_cannot_add_facts(self):
        facts = [dict(text="A", source="a.md"), dict(text="B", source="b.md")]

        def response(order):
            return io.BytesIO(
                json.dumps({"choices": [{"message": {"content": json.dumps(order)}}]}).encode()
            )

        env = {"CAUSALTWIN_LLM_KEY": "fake", "CAUSALTWIN_LLM_MODEL": "mock"}
        with (
            patch.dict(os.environ, env),
            patch(
                "urllib.request.urlopen",
                side_effect=[response([1, 0]), response(["new claim"]), OSError("offline")],
            ),
        ):
            self.assertEqual(explain(facts)["facts"], facts[::-1])
            self.assertEqual(explain(facts)["facts"], facts)
            self.assertEqual(explain(facts)["facts"], facts)

    def test_okf_input_priors_and_atomic_watch_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            data = base / "data"
            prior = base / "prior"
            dest = base / "updates"
            export_synthetic(data, steps=120, machines=1)
            write_concept(
                prior / "variables/temp.md",
                {"type": "Variable", "title": "temp", "x-causaltwin-roles": ["critical_proxies"]},
                "Temperature.",
            )
            src = [data / "telemetry.csv", data / "events.csv", data / "plant.json", prior]
            frame, cfg = load_inputs(*src)
            self.assertTrue(len(frame))
            self.assertIn("temp", cfg["roles"]["critical_proxies"])

            def make(path, **kwargs):
                (path / "okf").mkdir(parents=True)
                write_concept(
                    path / "okf/index.md", {"okf_version": "0.3", "title": "test"}, "Index."
                )

            with patch("causaltwin.watch.build", side_effect=make):
                a, changed = cycle(dest, *src)
                self.assertTrue(changed)
                same, changed = cycle(dest, *src)
                self.assertFalse(changed)
                self.assertEqual(a, same)
                with sqlite3.connect(dest / a["directory"] / "feedback.sqlite3") as db:
                    db.execute("CREATE TABLE feedback(note TEXT)")
                    db.execute("INSERT INTO feedback VALUES ('reviewed')")
                b, changed = cycle(dest, *src)
                self.assertTrue(changed)
                self.assertEqual(b["previous"], a["directory"])
                self.assertIn("new operator verdicts", b["triggers"])
            with patch("causaltwin.watch.build", side_effect=ValueError("bad batch")):
                with (data / "events.csv").open("a") as f:
                    f.write("\n")
                with self.assertRaises(ValueError):
                    cycle(dest, *src)
                self.assertEqual(json.loads((dest / "current.json").read_text(encoding="utf-8")), b)


if __name__ == "__main__":
    unittest.main()
