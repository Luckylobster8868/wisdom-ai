import unittest

from backend.agents.loop_guard import ExecutionLoopGuard


class ExecutionLoopGuardTests(unittest.TestCase):
    def test_allows_first_call_and_stops_identical_repeat(self):
        guard = ExecutionLoopGuard()
        payload = {"query": "current weather"}
        self.assertFalse(guard.is_repeat("web_search", payload))
        self.assertTrue(guard.is_repeat("web_search", payload))

    def test_changed_input_or_tool_is_not_a_repeat(self):
        guard = ExecutionLoopGuard()
        self.assertFalse(guard.is_repeat("web_search", {"query": "A"}))
        self.assertFalse(guard.is_repeat("web_search", {"query": "B"}))
        self.assertFalse(guard.is_repeat("fetch_url", {"url": "https://example.com"}))

    def test_detects_short_cycles_within_recent_window(self):
        guard = ExecutionLoopGuard(repeat_window=4)
        self.assertFalse(guard.is_repeat("read_file", {"filepath": "a.txt"}))
        self.assertFalse(guard.is_repeat("list_files", {"directory": ""}))
        self.assertTrue(guard.is_repeat("read_file", {"filepath": "a.txt"}))

    def test_old_calls_fall_out_of_window(self):
        guard = ExecutionLoopGuard(repeat_window=2)
        self.assertFalse(guard.is_repeat("read_file", {"filepath": "a.txt"}))
        self.assertFalse(guard.is_repeat("list_files", {"directory": ""}))
        self.assertFalse(guard.is_repeat("calculate", {"expression": "2+2"}))
        self.assertFalse(guard.is_repeat("read_file", {"filepath": "a.txt"}))


if __name__ == "__main__":
    unittest.main()
