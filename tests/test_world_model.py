import tempfile
import unittest
from pathlib import Path

from backend.knowledge.knowledge_base import Fact
from backend.knowledge.world_model import TemporalWorldModel


class TemporalWorldModelTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.model = TemporalWorldModel(Path(self.temp_dir.name) / "events.sqlite3")

    def test_timeline_is_scoped_to_user(self):
        fact_a = Fact(
            subject="wisdom", predicate="uses", obj="hipporag",
            source="user_message", session_id="session-a",
            timestamp="2026-11-29T10:00:00+00:00",
        )
        fact_b = Fact(
            subject="wisdom", predicate="uses", obj="chromadb",
            source="user_message", session_id="session-b",
            timestamp="2026-11-30T10:00:00+00:00",
        )
        self.model.record_facts([fact_a], user_id="user-a", session_id="session-a")
        self.model.record_facts([fact_b], user_id="user-b", session_id="session-b")

        timeline_a = self.model.timeline("wisdom", user_id="user-a")
        timeline_b = self.model.timeline("wisdom", user_id="user-b")

        self.assertEqual([event["object"] for event in timeline_a], ["hipporag"])
        self.assertEqual([event["object"] for event in timeline_b], ["chromadb"])

    def test_timeline_is_newest_first_and_context_is_retrievable(self):
        older = Fact(
            subject="project", predicate="uses", obj="python",
            timestamp="2026-11-28T10:00:00+00:00",
        )
        newer = Fact(
            subject="project", predicate="uses", obj="fastapi",
            timestamp="2026-11-29T10:00:00+00:00",
        )
        self.model.record_facts([older, newer], user_id="owner", session_id="s1")

        events = self.model.timeline("project", user_id="owner")
        context = self.model.context_for_text("Tell me about project", user_id="owner")

        self.assertEqual([event["object"] for event in events], ["fastapi", "python"])
        self.assertIn("TEMPORAL WORLD MODEL", context)
        self.assertIn("fastapi", context)

    def test_reasoning_distinguishes_changes_from_explicit_causality(self):
        facts = [
            Fact(
                subject="service", predicate="status", obj="healthy",
                timestamp="2026-11-28T10:00:00+00:00",
            ),
            Fact(
                subject="service", predicate="status", obj="degraded",
                timestamp="2026-11-29T10:00:00+00:00",
            ),
            Fact(
                subject="memory_leak", predicate="causes", obj="service_degradation",
                source="user_message",
                timestamp="2026-11-29T11:00:00+00:00",
            ),
        ]
        self.model.record_facts(facts, user_id="owner", session_id="s1")

        context = self.model.reasoning_context_for_text(
            "Explain the service status and memory leak", user_id="owner"
        )

        self.assertIn("healthy -> degraded", context)
        self.assertIn("not proof of causation", context)
        self.assertIn("memory_leak --[causes]--> service_degradation", context)

    def test_reasoning_context_does_not_leak_other_users(self):
        private_fact = Fact(
            subject="project", predicate="causes", obj="secret_outage",
            timestamp="2026-11-29T10:00:00+00:00",
        )
        self.model.record_facts([private_fact], user_id="user-a", session_id="s1")

        self.assertEqual(
            self.model.reasoning_context_for_text("project outage", user_id="user-b"),
            "",
        )

    def test_anonymous_facts_are_not_persisted(self):
        fact = Fact(subject="user", predicate="prefers", obj="python")
        self.assertEqual(
            self.model.record_facts([fact], user_id="anonymous", session_id="s1"),
            0,
        )
        self.assertEqual(self.model.timeline("user", user_id="anonymous"), [])



    def test_prediction_is_evaluated_against_later_observation(self):
        self.model.create_prediction(
            user_id="owner", subject="service", predicate="status",
            expected_object="healthy", rationale="Recent recovery trend",
            confidence=0.65, evidence="Two prior recovery observations",
        )
        self.assertEqual(len(self.model.pending_predictions("owner")), 1)
        later = Fact(subject="service", predicate="status", obj="healthy",
                     timestamp="2099-01-01T10:00:00+00:00")
        self.assertEqual(self.model.record_facts([later], user_id="owner"), 1)
        self.assertEqual(self.model.pending_predictions("owner"), [])
        self.assertEqual(self.model.prediction_metrics("owner"), {
            "correct": 1, "incorrect": 0, "expired": 0, "pending": 0, "accuracy": 1.0,
        })

    def test_prediction_mismatch_is_scored_and_isolated_by_user(self):
        for user in ("owner", "other"):
            self.model.create_prediction(
                user_id=user, subject="service", predicate="status",
                expected_object="healthy", rationale="Expected recovery", confidence=0.4,
            )
        later = Fact(subject="service", predicate="status", obj="degraded",
                     timestamp="2099-01-01T10:00:00+00:00")
        self.model.record_facts([later], user_id="owner")
        self.assertEqual(self.model.prediction_metrics("owner")["incorrect"], 1)
        self.assertEqual(self.model.prediction_metrics("other")["pending"], 1)

    def test_prediction_validation_and_anonymous_rejection(self):
        with self.assertRaises(ValueError):
            self.model.create_prediction(
                user_id="anonymous", subject="service", predicate="status",
                expected_object="healthy", rationale="test", confidence=0.5,
            )
        with self.assertRaises(ValueError):
            self.model.create_prediction(
                user_id="owner", subject="service", predicate="status",
                expected_object="healthy", rationale="test", confidence=1.5,
            )


    def test_scenario_simulation_traces_only_explicit_causal_links(self):
        facts = [
            Fact(subject="power_failure", predicate="causes", obj="service_outage",
                 confidence=0.8, source="verified_incident",
                 timestamp="2026-11-28T10:00:00+00:00"),
            Fact(subject="service_outage", predicate="leads_to", obj="missed_jobs",
                 confidence=0.5, source="incident_report",
                 timestamp="2026-11-28T10:05:00+00:00"),
            Fact(subject="service_outage", predicate="status", obj="degraded",
                 confidence=0.99, source="observation",
                 timestamp="2026-11-28T10:06:00+00:00"),
        ]
        self.model.record_facts(facts, user_id="owner")
        scenario = self.model.simulate_scenario(["power_failure"], user_id="owner")

        consequences = scenario["consequences"]
        self.assertEqual(
            [item["consequence"] for item in consequences],
            ["service_outage", "missed_jobs"],
        )
        self.assertEqual(consequences[1]["path"],
                         ["power_failure", "service_outage", "missed_jobs"])
        self.assertAlmostEqual(consequences[1]["confidence"], 0.4)
        self.assertIn("Only explicitly stored causal predicates are traversed.",
                      scenario["assumptions"])

    def test_scenario_simulation_is_user_scoped_and_cycle_safe(self):
        self.model.record_facts([
            Fact(subject="a", predicate="causes", obj="b",
                 timestamp="2026-11-28T10:00:00+00:00"),
            Fact(subject="b", predicate="causes", obj="a",
                 timestamp="2026-11-28T10:01:00+00:00"),
        ], user_id="owner")
        self.model.record_facts([
            Fact(subject="a", predicate="causes", obj="private_effect",
                 timestamp="2026-11-28T10:02:00+00:00"),
        ], user_id="other")

        owner_result = self.model.simulate_scenario(["a"], user_id="owner")
        other_result = self.model.simulate_scenario(["a"], user_id="other")
        self.assertEqual([x["consequence"] for x in owner_result["consequences"]], ["b"])
        self.assertEqual([x["consequence"] for x in other_result["consequences"]],
                         ["private_effect"])

    def test_scenario_simulation_handles_unknown_initiators(self):
        result = self.model.simulate_scenario(["unknown_condition"], user_id="owner")
        self.assertEqual(result["consequences"], [])
        self.assertEqual(result["initiators"], ["unknown_condition"])


if __name__ == "__main__":
    unittest.main()
