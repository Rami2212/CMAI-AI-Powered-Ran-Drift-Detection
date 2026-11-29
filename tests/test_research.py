import unittest
from collections import deque
import pandas as pd
from cmai.detector import fit, detect_partition
from cmai.evaluation import first_alert, summarize
from cmai.reporting import audit, template


class ResearchTests(unittest.TestCase):
    def test_missing_and_flagged_hours_age_reference(self):
        cfg = {"window_hours": 3, "min_history_hours": 2, "persistence_hours": 1,
               "z_threshold": 2, "kpis": ["x"]}
        train = pd.DataFrame({"cell_id": ["a"]*3, "timestamp": pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC"),
                              "split": "baseline", "x": [0., 1., 2.]})
        model = fit(train, cfg)
        state = {"a": {"x": deque([0., 1., 2.], maxlen=3)}}
        frame = train.iloc[:2].copy()
        frame["timestamp"] += pd.Timedelta(hours=3)
        frame["x"] = [100., float("nan")]
        result, _ = detect_partition(frame, model, state, {("a", "x"): 0}, cfg)
        self.assertTrue(result.iloc[0]["x__alert"])
        self.assertEqual(list(state["a"]["x"]), [2., None, None])

    def test_existing_episode_cannot_match_new_drift(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
                              "alert": [True, True, False, True]})
        self.assertEqual(first_alert(frame, "alert", frame.timestamp.iloc[1]), frame.timestamp.iloc[3].isoformat())

    def test_recall_excludes_unobservable_cases(self):
        labels = pd.DataFrame({"status": ["labeled_synthetic_test_scenario", "missing"],
                               "adaptive_hit": [True, False], "static_hit": [False, False],
                               "adaptive_delay_hours": [1., None], "static_delay_hours": [None, None],
                               "adaptive_pre_event_false_alerts": [0,0], "static_pre_event_false_alerts": [0,0]})
        control = pd.DataFrame({"cell_id":["a"],"timestamp":pd.to_datetime(["2025-01-01"],utc=True),
                                "x":[1.],"x__alert":[False],"x__static_alert":[False]})
        self.assertEqual(summarize(labels, control, {"kpis":["x"]})["adaptive"]["event_recall"], 1.)

    def test_tampered_llm_evidence_is_rejected(self):
        case = {"report_id":"r", "facts":[{"evidence_id":"f", "current_value":1,
                "training_baseline_mean":2, "deviation_from_training_mean":-1}]}
        report = template(case)
        self.assertTrue(audit(report,case)["publishable"])
        report = {**report,"facts":[{**case["facts"][0],"current_value":999}]}
        self.assertFalse(audit(report,case)["publishable"])

    def test_observational_data_cannot_be_called_simulated(self):
        case = {"report_id":"r", "condition":"observational_unflagged", "facts":[
            {"evidence_id":"f", "current_value":1., "training_baseline_mean":2., "deviation_from_training_mean":-1.}]}
        report = {**template(case), "summary":"These are simulated observations."}
        self.assertFalse(audit(report,case)["publishable"])


if __name__ == "__main__":
    unittest.main()
