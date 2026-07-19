from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.sanitize_notebooks import sanitize_notebook


class NotebookPrivacyTests(unittest.TestCase):
    def test_sanitizer_removes_outputs_execution_count_and_widgets(self) -> None:
        notebook = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": 7,
                    "outputs": [{"output_type": "stream", "text": ["private"]}],
                    "metadata": {},
                    "source": ["print('safe source')"],
                }
            ],
            "metadata": {"widgets": {"private": "state"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "research.ipynb"
            path.write_text(json.dumps(notebook), encoding="utf-8")
            self.assertTrue(sanitize_notebook(path))
            cleaned = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(cleaned["cells"][0]["outputs"], [])
            self.assertIsNone(cleaned["cells"][0]["execution_count"])
            self.assertNotIn("widgets", cleaned["metadata"])
            self.assertFalse(sanitize_notebook(path, check=True))


if __name__ == "__main__":
    unittest.main()
