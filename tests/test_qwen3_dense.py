from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_qwen3_dense import Qwen3OnnxEncoder


class _FakeTokenizer:
    def __call__(self, texts, **_kwargs):
        batch_size = len(texts)
        return {
            "input_ids": np.ones((batch_size, 3), dtype=np.int64),
            "attention_mask": np.ones((batch_size, 3), dtype=np.int64),
        }


class _FakeSession:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, _outputs, inputs):
        batch_size, sequence_length = inputs["input_ids"].shape
        self.batch_sizes.append(batch_size)
        hidden = np.ones((batch_size, sequence_length, 4), dtype=np.float32)
        return [hidden]


class Qwen3DenseSafetyTests(unittest.TestCase):
    def test_default_batch_is_safe_and_completed_run_resumes(self) -> None:
        encoder = Qwen3OnnxEncoder.__new__(Qwen3OnnxEncoder)
        encoder.tokenizer = _FakeTokenizer()
        encoder.session = _FakeSession()
        encoder.input_names = {"input_ids", "attention_mask", "position_ids"}

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "embeddings.npz"
            first = encoder.encode(
                ["one", "two", "three"],
                is_query=False,
                checkpoint_path=checkpoint,
            )

            self.assertEqual(encoder.session.batch_sizes, [1, 1, 1])
            self.assertEqual(first.shape, (3, 4))
            self.assertTrue(checkpoint.is_file())

            encoder.session.batch_sizes.clear()
            resumed = encoder.encode(
                ["one", "two", "three"],
                is_query=False,
                checkpoint_path=checkpoint,
            )

            self.assertEqual(encoder.session.batch_sizes, [])
            np.testing.assert_allclose(resumed, first)


if __name__ == "__main__":
    unittest.main()
