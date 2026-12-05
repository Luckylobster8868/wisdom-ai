"""Tests for security/auth.py (secret validation, API keys, SSRF protection)."""

import os
import socket
import unittest
from unittest.mock import patch

from security.auth import (
    constant_time_equals,
    extract_bearer_token,
    is_weak_secret,
    pinned_dns_context,
    resolve_and_validate_remote_url,
    validate_remote_node_url,
    verify_api_key,
    verify_shared_secret,
)


class TestSecurityAuth(unittest.TestCase):
    def test_constant_time_equals(self):
        self.assertTrue(constant_time_equals("abc123", "abc123"))
        self.assertFalse(constant_time_equals("abc123", "abc124"))
        self.assertFalse(constant_time_equals(None, "abc123"))
        self.assertFalse(constant_time_equals("abc123", None))

    def test_weak_secret_detection(self):
        self.assertTrue(is_weak_secret(""))
        self.assertTrue(is_weak_secret("change_me"))
        self.assertTrue(is_weak_secret("wisdom-secret-change-me"))
        self.assertTrue(is_weak_secret("short123"))
        self.assertFalse(is_weak_secret("sUp3r-str0ng-r4nd0m-secret"))

    def test_verify_shared_secret_fails_closed(self):
        with patch.dict(os.environ, {}, clear=True):
            ok, err = verify_shared_secret("anything", "ADMIN_SECRET")
            self.assertFalse(ok)
            self.assertIn("not configured", err)

        with patch.dict(os.environ, {"ADMIN_SECRET": "change_me"}, clear=True):
            ok, err = verify_shared_secret("change_me", "ADMIN_SECRET")
            self.assertFalse(ok)
            self.assertIn("placeholder", err)

        with patch.dict(os.environ, {"ADMIN_SECRET": "valid-strong-secret-99"}, clear=True):
            self.assertFalse(verify_shared_secret("wrong-secret", "ADMIN_SECRET")[0])
            self.assertTrue(verify_shared_secret("valid-strong-secret-99", "ADMIN_SECRET")[0])

    def test_extract_and_verify_api_key(self):
        self.assertEqual(extract_bearer_token("Bearer tok-123"), "tok-123")
        self.assertEqual(extract_bearer_token("bearer tok-123"), "tok-123")
        self.assertEqual(extract_bearer_token(None, "tok-456"), "tok-456")
        self.assertEqual(extract_bearer_token("Basic abc"), "")

        self.assertTrue(verify_api_key("key-two", ["key-one", "key-two"]))
        self.assertFalse(verify_api_key("key-three", ["key-one", "key-two"]))
        self.assertFalse(verify_api_key("", ["key-one"]))

    def test_ssrf_url_validation(self):
        # Reject insecure scheme & localhost/metadata/private IPs
        for bad in [
            "http://example.trycloudflare.com",
            "https://localhost:8080",
            "https://127.0.0.1:8080",
            "https://10.0.0.5:8080",
            "https://169.254.169.254/latest/meta-data",
            "https://user:pass@example.trycloudflare.com",
            "https://example.trycloudflare.com?foo=bar",
            "https://internal.service.local",
        ]:
            ok, _ = validate_remote_node_url(bad, allow_insecure_http=False, resolve_dns=False)
            self.assertFalse(ok, f"Expected SSRF rejection for {bad}")

        # Reject DNS resolving to private IP
        with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.50", 443))]):
            ok, err = validate_remote_node_url("https://rebind.example.com", resolve_dns=True)
            self.assertFalse(ok)
            self.assertIn("disallowed IP", err)

        # Accept valid public HTTPS URL and return pinned public IP
        with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]):
            ok, clean, pinned = resolve_and_validate_remote_url("https://my-node.trycloudflare.com/", resolve_dns=True)
            self.assertTrue(ok)
            self.assertEqual(clean, "https://my-node.trycloudflare.com")
            self.assertEqual(pinned, [(socket.AF_INET, "104.16.132.229")])

        # Enabling allow_insecure_http must NEVER bypass SSRF hostname/IP/DNS validation
        for ssrf_http in [
            "http://127.0.0.1:8080",
            "http://10.0.0.5:8080",
            "http://169.254.169.254/latest/meta-data",
            "http://localhost:8080",
            "http://service.internal:8080",
            "https://[::ffff:127.0.0.1]:8080",
            "https://100.64.0.1:8080",
        ]:
            ok, _ = validate_remote_node_url(ssrf_http, allow_insecure_http=True, resolve_dns=False)
            self.assertFalse(ok, f"allow_insecure_http=True bypassed SSRF check for {ssrf_http}")

        with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 8080))]):
            ok, err = validate_remote_node_url(
                "http://evil-rebind.example.com:8080",
                allow_insecure_http=True,
                resolve_dns=True,
            )
            self.assertFalse(ok)
            self.assertIn("disallowed IP", err)

        # Production unconditionally forbids http:// even when allow_insecure_http=True
        with patch.dict(os.environ, {"ENVIRONMENT": "production"}, clear=False):
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 8080))]):
                ok, err = validate_remote_node_url(
                    "http://public-node.example.com:8080",
                    allow_insecure_http=True,
                    resolve_dns=True,
                )
                self.assertFalse(ok)
                self.assertIn("production", err)

        # Development allows public http:// when explicitly enabled, and pins DNS in context
        with patch.dict(os.environ, {"ENVIRONMENT": "development"}, clear=False):
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 8080))]):
                ok, clean, pinned = resolve_and_validate_remote_url(
                    "http://public-node.example.com:8080",
                    allow_insecure_http=True,
                    resolve_dns=True,
                )
                self.assertTrue(ok)
                self.assertEqual(clean, "http://public-node.example.com:8080")

        orig_gai = socket.getaddrinfo
        with pinned_dns_context("https://rebind.example.com", [(socket.AF_INET, "104.16.132.229")]):
            res = socket.getaddrinfo("rebind.example.com", 443, type=socket.SOCK_STREAM)
            self.assertEqual(res[0][4][:2], ("104.16.132.229", 443))
        self.assertIs(socket.getaddrinfo, orig_gai)


if __name__ == "__main__":
    unittest.main()
