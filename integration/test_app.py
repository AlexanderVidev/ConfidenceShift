import json
import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import app
from artifacts import manifest_for
from config import ROOT_DIR
from prediction import _load
from registry import MODELS
from splits import PROTOCOL

client = TestClient(app)
fixture = json.loads((PROTOCOL / "prediction.json").read_text())


def dashboard():
    return AppTest.from_file(str(ROOT_DIR / "src/dashboard.py"), default_timeout=900 if os.getenv("REAL_WEIGHTS") else 90).run()


class Service(unittest.TestCase):
    def test_routes(self):
        response = client.get("/models")
        self.assertEqual([m["model_id"] for m in response.json()], list(MODELS))
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertIn("/predict", client.get("/openapi.json").json()["paths"])

    @patch("prediction._infer", return_value=(np.zeros((1, 2)), False))
    def test_fixture(self, infer):
        synthetic = dict(manifest_for("distilbert"), run_id="synthetic",
                         parameters=dict(temperature=2, slope=1, intercept=-1))
        with patch("api.manifest_for", return_value=synthetic):
            self.assertEqual(client.post("/predict", json=fixture["request"]).json(),
                             fixture["response"])

    def test_errors(self):
        invalid = json.loads((PROTOCOL / "invalid.json").read_text())
        self.assertEqual(client.post("/predict", json=invalid["request"]).json(), invalid["response"])
        for bad in [dict(text="x"*10001), dict(threshold=False), dict(model_id="../weights"),
                    dict(threshold="0.6"), dict(threshold=1.1), dict(threshold=.49), dict(extra=1)]:
            body = dict(fixture["request"], **bad)
            response = client.post("/predict", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(body["text"], response.text)
        with patch("prediction._infer", side_effect=OSError("private path")):
            response = client.post("/predict", json=fixture["request"])
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("private", response.text)

    @patch("api.manifest_for", side_effect=FileNotFoundError)
    def test_degraded(self, _):
        self.assertEqual(client.get("/health").json(), {"status": "degraded", "manifests_ready": 0})
        self.assertEqual(client.post("/predict", json=fixture["request"]).status_code, 503)

    def test_dashboard(self):
        ui = dashboard()
        self.assertFalse(ui.exception)
        self.assertTrue(any("1,806 accepted" in m.value for m in ui.markdown))
        self.assertTrue(any("561 accepted" in m.value for m in ui.markdown))
        ui.slider[0].set_value(100).run()
        self.assertTrue(any("Unavailable" in m.value for m in ui.caption))
        ui.selectbox[1].set_value("SST-2").run()
        self.assertFalse(ui.exception)
        ui.radio[0].set_value("Live prediction").run()
        ui.text_area[0].set_value(" ").run()
        ui.button[0].click().run()
        self.assertTrue(ui.warning)
        with patch("prediction._infer", return_value=(np.zeros((1, 2)), True)):
            ui.text_area[0].set_value("Review").run()
            ui.slider[0].set_value(50).run()
            ui.button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(len(ui.success), 3)
            self.assertTrue(any("512" in w.value for w in ui.warning))
            ui.text_area[0].set_value("Different review").run()
            self.assertFalse(ui.success)


@unittest.skipUnless(os.getenv("REAL_WEIGHTS") == "1", "Opt in to model downloads")
class RealWeights(unittest.TestCase):
    def test_ui_api_parity_and_cache(self):
        ui = dashboard()
        ui.radio[0].set_value("Live prediction").run()
        for model in MODELS:
            _load.cache_clear()
            req = dict(model_id=model, text="The ending was a pleasant surprise.", threshold=.95)
            ui.selectbox[0].set_value(model).run()
            ui.text_area[0].set_value(req["text"]).run()
            ui.button[0].click().run()
            expected = ui.session_state.prediction
            self.assertEqual(expected["model_id"], model)
            for _ in range(2):
                result = client.post("/predict", json=req).json()
                for name, score in result["results"].items():
                    reference = expected["results"][name]
                    for field in ("confidence", "positive_probability"):
                        self.assertAlmostEqual(score[field], reference[field], delta=1e-5)
                    for field in ("label", "review"):
                        self.assertEqual(score[field], reference[field])
            self.assertEqual(_load.cache_info().misses, 1)
