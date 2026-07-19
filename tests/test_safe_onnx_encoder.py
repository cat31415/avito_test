from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.safe_onnx_encoder import OnnxSentenceEncoder


class _FakeTokenizer:
    def __call__(self, texts, **_kwargs):
        return {
            "input_ids": np.ones((len(texts), 4), dtype=np.int64),
            "attention_mask": np.ones((len(texts), 4), dtype=np.int64),
        }


class _FakeSession:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, _outputs, inputs):
        batch_size, sequence_length = inputs["input_ids"].shape
        self.batch_sizes.append(batch_size)
        return [
            np.ones((batch_size, sequence_length, 6), dtype=np.float32)
        ]


class OnnxDenseSafetyTests(unittest.TestCase):
    def test_default_batch_is_safe_and_completed_run_resumes(self) -> None:
        encoder = OnnxSentenceEncoder.__new__(OnnxSentenceEncoder)
        encoder.tokenizer = _FakeTokenizer()
        encoder.session = _FakeSession()
        encoder.input_names = {"input_ids", "attention_mask"}
        encoder.output_name = "last_hidden_state"
        encoder.namespace = "test-encoder"

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "onnx-embeddings.npz"
            first = encoder.encode(
                ["one", "two", "three"],
                prefix="search_document: ",
                checkpoint_path=checkpoint,
            )

            self.assertEqual(encoder.session.batch_sizes, [1, 1, 1])
            self.assertEqual(first.shape, (3, 6))

            encoder.session.batch_sizes.clear()
            resumed = encoder.encode(
                ["one", "two", "three"],
                prefix="search_document: ",
                checkpoint_path=checkpoint,
            )

            self.assertEqual(encoder.session.batch_sizes, [])
            np.testing.assert_allclose(resumed, first)


if __name__ == "__main__":
    unittest.main()
