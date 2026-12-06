import tempfile, unittest
from pathlib import Path
from uuid import uuid4
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from causaltwin import plant
from causaltwin.core import align, event_counts, future, threshold, ancestors
from causaltwin.evidence import Search, validate
from causaltwin.service import create_app, DEFAULT
from causaltwin.twin import choose, conformal


class DataAndCausality(unittest.TestCase):
    def test_design_matrix_uses_only_available_history(self):
        f = pd.DataFrame(
            {
                "machine": ["a"] * 4 + ["b"] * 4,
                "event": [0, 0, 1, 0, 0, 1, 0, 0],
                "failure": [0, 0, 1, 0, 0, 0, 0, 1],
            }
        )
        self.assertEqual(event_counts(f, ["event"], 3)[1, 0], 0)
        self.assertEqual(event_counts(f, ["event"], 3, True)[1, 0], 1)
        self.assertTrue(np.isnan(future(f, 2)[2]))
        self.assertTrue(np.isnan(future(f, 2)[3]))
        self.assertEqual(future(f, 2)[4], 0)
        self.assertEqual(future(f, 2)[5], 1)

    def test_asof_handles_gaps_and_machine_boundaries(self):
        t = pd.DataFrame(
            {
                "time": ["2020-01-01 00:00", "2020-01-01 00:02", "2020-01-01 00:05"],
                "machine": "a",
                "x": [1, np.nan, 8],
                "y": [2, 7, 9],
            }
        )
        e = pd.DataFrame({"time": ["2020-01-01 00:00:35"], "machine": "a", "type": "failure"})
        f = align(t, e, ["x", "y"], [], "1min", 1)
        self.assertEqual(f.minute.tolist(), [0, 1, 5])
        self.assertEqual(f.failure.tolist(), [0, 1, 0])
        self.assertEqual(f.x.tolist(), [1, 1, 8])
        self.assertNotEqual(f.machine.iat[0], f.machine.iat[-1])

    def test_gate_and_cycles(self):
        self.assertIsNone(threshold([1, -1], 0.2))
        self.assertEqual(threshold([1] * 5, 0.2), 1)
        ed = [dict(source=a, target=b) for a, b in [("a", "b"), ("b", "a"), ("b", "failure")]]
        self.assertEqual(ancestors(ed, "failure"), {"a", "b"})

    def test_oracle_negative_control(self):
        risk = plant.oracle(np.full(9, 0.55), [{}, {"damper": 1.0}], 1300, 2000, 120, 100, 19)
        self.assertEqual(risk[0], risk[1])

    def test_conformal_and_selection(self):
        self.assertIsNone(conformal([0.1, 0.2], 0.8))
        self.assertEqual(conformal([0.1, 0.2, 0.3, 0.4, 0.5], 0.8), 0.5)
        r = [
            dict(id=k, risk=v, cost=c, path=True)
            for k, v, c in [("baseline", 0.8, 0), ("small", 0.45, 1), ("large", 0.3, 2)]
        ]
        self.assertEqual(choose(r, 3, 0.4, 0.1)["action"], "small")
        self.assertTrue(choose(r, 0, 0.4, 0.1)["abstained"])
        self.assertTrue(choose(r, 3, 0.4, 0.4)["abstained"])
        self.assertTrue(choose(r, 3, 0.4, 0.1, True)["abstained"])


class OperatorAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.client = TestClient(create_app(DEFAULT, Path(cls.tmp.name) / "test.db"))
        cls.report = cls.client.get("/api/report").json()
        cls.inc = cls.report["incidents"][0]

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.tmp.cleanup()

    def test_workspace_loads_one_replay_and_fetches_the_rest_on_demand(self):
        response = self.client.get("/api/workspace")
        self.assertEqual(response.status_code, 200)
        projected = response.json()
        self.assertGreater(len(self.report["incidents"]), 1)
        self.assertEqual(sum("traces" in i for i in projected["incidents"]), 1)
        for i in self.report["incidents"]:
            detail = self.client.get("/api/incidents/" + i["id"]).json()
            self.assertEqual(detail["traces"], i["traces"])
            self.assertEqual(detail["actions"], i["actions"])
            self.assertNotIn("state", detail)
        self.assertEqual(self.client.get("/api/incidents/missing-case").status_code, 404)

    def test_endpoints(self):
        for endpoint in [
            "/",
            "/api/health",
            "/api/alerts",
            "/api/incidents",
            "/api/graph",
            "/api/drift",
            "/openapi.json",
        ]:
            self.assertEqual(self.client.get(endpoint).status_code, 200)
        self.assertEqual(
            self.client.get("/api/concept", params={"path": "../twin.json"}).status_code, 404
        )

    def test_guarded_whatif_and_live_rollout(self):
        post = lambda settings: self.client.post(
            "/whatif", json={"incident": self.inc["id"], "settings": settings}
        )
        self.assertEqual(post({"rpm": 10}).status_code, 422)
        self.assertEqual(post({"vibration": 0.3}).status_code, 422)
        base = post({}).json()
        damper = post({"damper": 1}).json()
        self.assertAlmostEqual(base["risk"], damper["risk"])
        self.assertFalse(damper["path"])
        resp = post({"lube": 0.471234}).json()
        self.assertIsNone(resp["interval"])
        self.assertLessEqual(resp["risk"], 1)
        self.assertAlmostEqual(base["risk"] - resp["risk"], resp["gain"])

    def test_idempotent_feedback(self):
        body = dict(
            incident=self.inc["id"],
            action="baseline",
            request_id=str(uuid4()),
            verdict="observed",
            note="Test",
        )
        for _ in range(2):
            self.assertEqual(self.client.post("/api/feedback", json=body).status_code, 200)
        self.assertEqual(len(self.client.get("/api/feedback/" + self.inc["id"]).json()), 1)
        self.assertEqual(
            self.client.post("/api/feedback", json=dict(body, note="different")).status_code, 409
        )

    def test_portable_detector_matches_batch_prediction(self):
        i = self.inc
        r = self.report
        frame = plant.generate(r["seed"], r["machines"], r["steps"])
        hist = frame.loc[
            (frame.machine == i["machine"]) & (frame.minute <= i["minute"]),
            ["minute"] + plant.SENSORS + plant.EVENTS,
        ].to_dict("records")
        res = self.client.post("/api/score", json={"history": hist})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertAlmostEqual(res.json()["risk"], i["alert"], places=10)
        self.assertEqual(
            self.client.post("/api/score", json={"history": [hist[0], hist[5]]}).status_code, 422
        )

    def test_grounding_links_and_defaults(self):
        validate(DEFAULT / "okf")
        self.assertTrue(Search(DEFAULT / "okf").query("wear failure"))
        for i in self.report["incidents"]:
            self.assertEqual(self.client.get("/api/recommend/" + i["id"]).json(), i["decision"])
            narration = self.client.get("/api/explanation/" + i["id"]).json()
            for fact in narration["facts"]:
                self.assertEqual(
                    self.client.get("/api/concept", params={"path": fact["source"]}).status_code,
                    200,
                )


if __name__ == "__main__":
    unittest.main()
