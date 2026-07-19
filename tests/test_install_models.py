from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.install_models import (
    DENSE_MODEL_REQUIRED_FILES,
    dense_model_is_installed,
    missing_dense_model_files,
    normalize_proxy_environment,
)


class ProxyEnvironmentTests(unittest.TestCase):
    def test_repairs_malformed_lowercase_proxy_from_uppercase(self) -> None:
        env = {
            "https_proxy": "http:///user:pass@example.invalid:7104",
            "HTTPS_PROXY": "http://user:pass@example.test:7104",
        }

        notes = normalize_proxy_environment(env)

        self.assertEqual(env["https_proxy"], env["HTTPS_PROXY"])
        self.assertIn("https_proxy repaired from HTTPS_PROXY", notes[0])
        self.assertNotIn("user:pass", notes[0])

    def test_removes_malformed_proxy_without_valid_fallback(self) -> None:
        env = {
            "https_proxy": "http:///user:pass@example.invalid:7104",
        }

        notes = normalize_proxy_environment(env)

        self.assertNotIn("https_proxy", env)
        self.assertEqual(notes, ["https_proxy removed because it is malformed"])

    def test_removes_proxy_with_invalid_port(self) -> None:
        env = {
            "HTTPS_PROXY": "http://example.test:not-a-port",
        }

        notes = normalize_proxy_environment(env)

        self.assertNotIn("HTTPS_PROXY", env)
        self.assertEqual(notes, ["HTTPS_PROXY removed because it is malformed"])


class DenseModelValidationTests(unittest.TestCase):
    def test_empty_model_directory_is_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)

            self.assertFalse(dense_model_is_installed(model_dir))
            self.assertEqual(
                missing_dense_model_files(model_dir),
                DENSE_MODEL_REQUIRED_FILES,
            )

    def test_required_files_mark_model_as_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            for relative_path in DENSE_MODEL_REQUIRED_FILES:
                path = model_dir / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("ok", encoding="utf-8")

            self.assertTrue(dense_model_is_installed(model_dir))
            self.assertEqual(missing_dense_model_files(model_dir), [])


if __name__ == "__main__":
    unittest.main()
