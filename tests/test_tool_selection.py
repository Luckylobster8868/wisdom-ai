import unittest
from types import SimpleNamespace

from backend.agents.tool_selection import build_tool_candidates


class ToolSelectionTests(unittest.TestCase):
    def setUp(self):
        self.specs = {
            "read_file": SimpleNamespace(
                description="Read a file from the agent workspace",
                permission=SimpleNamespace(value="safe"),
            ),
            "write_file": SimpleNamespace(
                description="Write content to a file in the agent workspace",
                permission=SimpleNamespace(value="confirm"),
            ),
            "execute_python": SimpleNamespace(
                description="Execute Python code in an isolated sandbox",
                permission=SimpleNamespace(value="restricted"),
            ),
        }

    def test_candidates_use_registered_tools_and_copy_inputs(self):
        source = {"tool": "read_file", "input": {"filepath": "a.txt"}}
        candidates = build_tool_candidates("read file", [source], self.specs)
        self.assertEqual(candidates[0]["tool"], "read_file")
        self.assertEqual(candidates[0]["input"], {"filepath": "a.txt"})
        self.assertIsNot(candidates[0]["input"], source["input"])

    def test_unregistered_or_malformed_candidates_are_ignored(self):
        candidates = build_tool_candidates(
            "run", [
                {"tool": "not_registered", "input": {}},
                {"tool": "read_file", "input": "not a dict"},
            ], self.specs,
        )
        self.assertEqual(candidates, [])

    def test_risk_comes_from_permission_not_model_output(self):
        candidates = build_tool_candidates(
            "execute Python code", [
                {"tool": "execute_python", "input": {"code": "1+1"}, "risk": 0.0},
                {"tool": "write_file", "input": {"filepath": "a", "content": "b"}},
            ], self.specs,
        )
        self.assertEqual(candidates[0]["risk"], 0.95)
        self.assertEqual(candidates[1]["risk"], 0.55)

    def test_observed_latency_updates_cost_estimate(self):
        candidate = build_tool_candidates(
            "read file", [{"tool": "read_file", "input": {"filepath": "a"}}],
            self.specs, {"read_file": {"calls": 2, "ms_total": 4000}},
        )[0]
        self.assertEqual(candidate["cost"], 0.2)


if __name__ == "__main__":
    unittest.main()
