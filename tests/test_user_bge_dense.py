from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_user_bge_dense import SAFE_BATCH_SIZE, encode_length_sorted


class _LengthEncoder:
    def encode(self, texts, **kwargs):
        self.seen = list(texts)
        self.batch_size = kwargs["batch_size"]
        return np.asarray([[len(text)] for text in texts], dtype=np.float32)


class UserBgeDenseTests(unittest.TestCase):
    def test_length_sorting_restores_original_embedding_order(self) -> None:
        encoder = _LengthEncoder()
        texts = ["longest", "x", "medium"]

        with tempfile.TemporaryDirectory() as temporary_directory:
            result = encode_length_sorted(
                encoder,
                texts,
                Path(temporary_directory) / "checkpoint.npz",
            )

        self.assertEqual(encoder.seen, ["x", "medium", "longest"])
        self.assertEqual(encoder.batch_size, SAFE_BATCH_SIZE)
        np.testing.assert_array_equal(result.ravel(), [7, 1, 6])


if __name__ == "__main__":
    unittest.main()
