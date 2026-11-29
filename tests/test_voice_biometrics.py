import unittest
from unittest.mock import patch

import voice_biometrics


class VoiceBiometricsFailClosedTests(unittest.TestCase):
    def test_missing_resemblyzer_denies_access(self):
        with patch.object(voice_biometrics, "RESEMBLYZER_OK", False):
            result = voice_biometrics.verify(b"audio")
        self.assertFalse(result.authorized)
        self.assertIn("unavailable", result.reason)

    def test_empty_enrollment_denies_access(self):
        with (
            patch.object(voice_biometrics, "RESEMBLYZER_OK", True),
            patch.object(voice_biometrics, "get_all_profiles", return_value=[]),
        ):
            result = voice_biometrics.verify(b"audio")
        self.assertFalse(result.authorized)
        self.assertIn("no voice profiles enrolled", result.reason)

    def test_profile_database_error_denies_access(self):
        with (
            patch.object(voice_biometrics, "RESEMBLYZER_OK", True),
            patch.object(voice_biometrics, "get_all_profiles", side_effect=RuntimeError("database unavailable")),
        ):
            result = voice_biometrics.verify(b"audio")
        self.assertFalse(result.authorized)
        self.assertIn("lookup failed", result.reason)

    def test_matching_profile_still_authorizes_correct_role(self):
        profile = {"name": "owner", "role": "owner", "embedding": object()}
        with (
            patch.object(voice_biometrics, "RESEMBLYZER_OK", True),
            patch.object(voice_biometrics, "get_all_profiles", return_value=[profile]),
            patch.object(voice_biometrics, "extract_embedding", return_value=object()),
            patch.object(voice_biometrics, "cosine_similarity", return_value=0.95),
            patch.object(voice_biometrics, "update_last_seen") as update_seen,
        ):
            result = voice_biometrics.verify(b"audio", require_role="owner")
        self.assertTrue(result.authorized)
        self.assertEqual(result.name, "owner")
        update_seen.assert_called_once_with("owner")


if __name__ == "__main__":
    unittest.main()
