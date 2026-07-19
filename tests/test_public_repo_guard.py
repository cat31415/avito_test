from __future__ import annotations

import unittest

from scripts.check_public_repo import is_forbidden_path


class PublicRepositoryGuardTests(unittest.TestCase):
    def test_private_and_generated_paths_are_rejected(self) -> None:
        forbidden = [
            "data/test.f",
            "data/processed/features.parquet",
            "models/model.safetensors",
            "outputs/answer-old.csv",
            "answer.csv",
            ".env",
            ".env.local",
            "credentials.pem",
        ]

        for path in forbidden:
            with self.subTest(path=path):
                self.assertTrue(is_forbidden_path(path))

    def test_public_source_and_documentation_are_allowed(self) -> None:
        allowed = [
            "data/README.md",
            "README.md",
            "src/improved_ranker.py",
            "notebooks/01_data_analysis.ipynb",
            ".env.example",
        ]

        for path in allowed:
            with self.subTest(path=path):
                self.assertFalse(is_forbidden_path(path))


if __name__ == "__main__":
    unittest.main()
