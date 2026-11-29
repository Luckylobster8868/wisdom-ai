import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "WISDOM_AGENT_SETUP_LINUX.sh"


class LinuxInstallerTests(unittest.TestCase):
    def test_installer_exists_and_has_valid_bash_syntax(self):
        self.assertTrue(INSTALLER.is_file())
        result = subprocess.run(
            ["bash", "-n", str(INSTALLER)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_installer_uses_user_service_and_private_credentials(self):
        source = INSTALLER.read_text(encoding="utf-8")
        for expected in (
            "systemctl --user enable --now wisdom-agent.service",
            "EnvironmentFile=",
            "chmod 600",
            "Restart=on-failure",
            "WISDOM_AGENT_SECRET",
            "WAYLAND_DISPLAY",
            "DISPLAY",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, source)

    def test_installer_does_not_require_root(self):
        source = INSTALLER.read_text(encoding="utf-8")
        self.assertNotIn("sudo systemctl", source)
        self.assertNotIn("sudo pip", source)
        self.assertIn("systemd user session is required", source)


if __name__ == "__main__":
    unittest.main()
