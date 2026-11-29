import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.cognition import goal_engine


class GoalEngineDomainTests(unittest.TestCase):
    def test_learning_goal_progress_uses_its_domain_and_survives_reload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            goals_file = Path(temp_dir) / "active_goals.json"
            history_file = Path(temp_dir) / "goal_history.jsonl"
            with patch.object(goal_engine, "_GOALS_FILE", goals_file), patch.object(
                goal_engine, "_HIST_FILE", history_file
            ):
                engine = goal_engine.GoalEngine()
                created = engine.infer_goals(
                    message="Explain Python basics",
                    session_id="session-123",
                    domain="coding",
                )
                learning_goal = next(g for g in created if g.goal_type == goal_engine.USER)

                engine.update_from_interaction(
                    message="Explain Python basics",
                    response="Python uses readable syntax and dynamic typing.",
                    domain="coding",
                    quality=8.0,
                    verified=True,
                )

                self.assertEqual(learning_goal.domain, "coding")
                self.assertEqual(learning_goal.progress, 0.08)
                self.assertTrue(learning_goal.sub_goals[0].completed)

                reloaded = goal_engine.GoalEngine()
                restored = reloaded._active_goals[learning_goal.goal_id]
                self.assertEqual(restored.domain, "coding")
                self.assertEqual(restored.progress, 0.08)


if __name__ == "__main__":
    unittest.main()
