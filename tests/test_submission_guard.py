from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.run_improved import file_sha256, write_approved_answer


class SubmissionGuardTests(unittest.TestCase):
    def test_matching_submission_is_written_atomically(self) -> None:
        frame = pd.DataFrame({"query_id": [1], "prediction": ["10 11"]})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "answer.csv"
            expected = Path(directory) / "expected.csv"
            frame.to_csv(expected, index=False)
            digest = file_sha256(expected)
            with patch("src.run_improved.APPROVED_ANSWER_SHA256", digest):
                self.assertEqual(write_approved_answer(frame, output), digest)
            self.assertEqual(output.read_bytes(), expected.read_bytes())

    def test_mismatch_keeps_existing_answer_untouched(self) -> None:
        frame = pd.DataFrame({"query_id": [1], "prediction": ["10 11"]})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "answer.csv"
            output.write_bytes(b"approved\n")
            with patch("src.run_improved.APPROVED_ANSWER_SHA256", "0" * 64):
                with self.assertRaisesRegex(RuntimeError, "left untouched"):
                    write_approved_answer(frame, output)
            self.assertEqual(output.read_bytes(), b"approved\n")
            self.assertEqual(list(Path(directory).glob(".answer-*.csv")), [])


if __name__ == "__main__":
    unittest.main()
