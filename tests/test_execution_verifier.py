import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.agents.execution_verifier import ExecutionVerifier


class ExecutionVerifierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.verifier = ExecutionVerifier(self.root)

    @staticmethod
    def result(success=True, output="ok", error=""):
        return SimpleNamespace(success=success, output=output, error=error)

    def test_write_is_verified_against_actual_file_contents(self):
        target = self.root / "notes.txt"
        target.write_text("expected", encoding="utf-8")
        verdict = self.verifier.verify(
            "write_file", {"filepath": "notes.txt", "content": "expected"},
            self.result(output="Saved notes.txt"),
        )
        self.assertTrue(verdict["verified"])
        self.assertEqual(verdict["status"], "verified")

    def test_write_with_mismatched_content_is_not_verified(self):
        (self.root / "notes.txt").write_text("different", encoding="utf-8")
        verdict = self.verifier.verify(
            "write_file", {"filepath": "notes.txt", "content": "expected"},
            self.result(),
        )
        self.assertFalse(verdict["verified"])
        self.assertEqual(verdict["status"], "failed")

    def test_failed_execution_is_never_marked_verified(self):
        verdict = self.verifier.verify(
            "calculate", {"expression": "1/0"},
            self.result(False, error="Division by zero"),
        )
        self.assertEqual(verdict["status"], "failed")

    def test_empty_success_output_fails_verification(self):
        verdict = self.verifier.verify("calculate", {"expression": "2+2"}, self.result(output=""))
        self.assertFalse(verdict["verified"])

    def test_workspace_escape_is_rejected(self):
        verdict = self.verifier.verify(
            "write_file",
            {"filepath": "../outside.txt", "content": "x"},
            self.result(),
        )
        self.assertFalse(verdict["verified"])
        self.assertIn("outside", verdict["reason"])

    def test_unknown_tool_is_explicitly_unverified(self):
        verdict = self.verifier.verify("new_tool", {}, self.result())
        self.assertEqual(verdict["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
