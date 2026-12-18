import unittest
from unittest.mock import patch

from web_app import app, circular_error_deg, cluster_detections, estimate_energy


class OrientationAnalysisTests(unittest.TestCase):
    def test_circular_error_crosses_north(self):
        self.assertAlmostEqual(circular_error_deg(359.0, 1.0), 2.0)

    def test_cluster_merges_angles_across_zero(self):
        detections = [
            {"azimuth_deg": 359.0, "confidence": 0.9},
            {"azimuth_deg": 2.0, "confidence": 0.8},
            {"azimuth_deg": 90.0, "confidence": 0.7},
        ]

        groups = cluster_detections(detections, tolerance_deg=5.0)

        self.assertEqual([group["count"] for group in groups], [2, 1])
        self.assertLess(circular_error_deg(groups[0]["azimuth_deg"], 0.0), 2.0)
        self.assertEqual(detections[0]["orientation_id"], detections[1]["orientation_id"])

    def test_energy_is_positive_and_penalizes_opposite_direction(self):
        groups = [
            {"id": 1, "count": 10, "azimuth_deg": 180.0},
            {"id": 2, "count": 10, "azimuth_deg": 0.0},
        ]

        estimates = estimate_energy(groups, 0.4, 1500.0, 0.2, 180.0)

        self.assertEqual(estimates[0]["annual_kwh"], 6000.0)
        self.assertGreater(estimates[0]["annual_kwh"], estimates[1]["annual_kwh"])


class WebRequestTests(unittest.TestCase):
    def test_missing_api_key_returns_client_error(self):
        with patch.dict("os.environ", {"ROBOFLOW_API_KEY": ""}):
            response = app.test_client().post("/api/analyze", data={"source": "upload"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("ROBOFLOW_API_KEY", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()