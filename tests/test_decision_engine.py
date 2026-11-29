import tempfile
import unittest
from pathlib import Path

from backend.cognition.decision_engine import DecisionEngine


class DecisionEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.engine = DecisionEngine(Path(self.temp_dir.name) / "decisions.sqlite3")

    def test_ranks_candidates_and_persists_selected_decision(self):
        result = self.engine.decide(
            actions=[
                {"id": "fast", "description": "quick workaround", "expected_benefit": 0.7,
                 "cost": 0.2, "risk": 0.6, "reversibility": 0.3, "goal_alignment": 0.5},
                {"id": "safe", "description": "reliable reversible fix", "expected_benefit": 0.8,
                 "cost": 0.3, "risk": 0.1, "reversibility": 0.9, "goal_alignment": 0.9},
            ],
            user_id="owner",
        )
        self.assertEqual(result["selected"]["id"], "safe")
        self.assertTrue(result["decision_id"])
        self.assertEqual(len(result["alternatives"]), 1)
        self.assertIn("No action was executed", result["warning"])
        self.assertEqual(self.engine.performance("owner")["pending"], 1)

    def test_constraints_exclude_high_risk_and_high_cost_options(self):
        result = self.engine.decide(
            actions=[
                {"id": "risky", "description": "risky", "expected_benefit": 1,
                 "cost": 0.1, "risk": 0.9},
                {"id": "expensive", "description": "expensive", "expected_benefit": 1,
                 "cost": 0.9, "risk": 0.1},
            ],
            user_id="owner", max_risk=0.5, max_cost=0.5,
        )
        self.assertIsNone(result["selected"])
        self.assertEqual(len(result["rejected"]), 2)

    def test_goal_alignment_can_be_derived_from_active_goals(self):
        result = self.engine.decide(
            actions=[
                {"id": "learn", "description": "learn python programming",
                 "expected_benefit": 0.7, "cost": 0.2, "risk": 0.1},
                {"id": "travel", "description": "plan travel itinerary",
                 "expected_benefit": 0.7, "cost": 0.2, "risk": 0.1},
            ],
            user_id="owner", goals=[{"description": "learn python", "status": "active"}],
        )
        self.assertEqual(result["selected"]["id"], "learn")
        self.assertGreater(result["selected"]["goal_alignment"],
                           result["alternatives"][0]["goal_alignment"])

    def test_outcome_tracking_is_user_scoped_and_updates_once(self):
        result = self.engine.decide(
            actions=[{"id": "fix", "description": "fix issue", "expected_benefit": 0.8,
                      "cost": 0.2, "risk": 0.1}],
            user_id="owner",
        )
        decision_id = result["decision_id"]
        self.assertFalse(self.engine.record_outcome(decision_id, "other", 1.0))
        self.assertTrue(self.engine.record_outcome(decision_id, "owner", 0.9, "Issue resolved"))
        self.assertFalse(self.engine.record_outcome(decision_id, "owner", 0.1))
        self.assertEqual(self.engine.performance("owner"), {
            "decisions": 1, "scored": 1, "pending": 0, "mean_outcome": 0.9,
        })
        self.assertEqual(self.engine.performance("other")["decisions"], 0)

    def test_rejects_anonymous_identity_and_invalid_scores(self):
        with self.assertRaises(ValueError):
            self.engine.decide([], user_id="anonymous")
        with self.assertRaises(ValueError):
            self.engine.decide(
                [{"id": "bad", "description": "bad", "expected_benefit": 1.2,
                  "cost": 0.2, "risk": 0.1}], user_id="owner",
            )


if __name__ == "__main__":
    unittest.main()
