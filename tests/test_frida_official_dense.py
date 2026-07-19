from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_frida_official_dense import (
    encode_checkpointed,
    encode_length_sorted,
    deduplicate_texts,
    frida_document_chunks,
)


class _FakeSentenceTransformer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str, int]] = []

    def encode(self, texts, *, prompt_name, batch_size, **_kwargs):
        self.calls.append((list(texts), prompt_name, batch_size))
        values = np.asarray([[len(text), 1.0, 2.0] for text in texts], dtype=np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)


class FridaOfficialDenseTests(unittest.TestCase):
    def test_text_deduplication_preserves_inverse_order(self) -> None:
        unique, inverse = deduplicate_texts(["second", "first", "second"])
        self.assertEqual(unique, ["second", "first"])
        self.assertEqual(
            [unique[position] for position in inverse],
            [
                "second",
                "first",
                "second",
            ],
        )

    def test_document_chunks_preserve_metadata_and_cover_tail(self) -> None:
        body_words = [f"word{position}" for position in range(175)]
        source = pd.DataFrame(
            {
                "article_id": [42],
                "embedding_text": [
                    "Название статьи: Доставка\nРаздел: Отправка\n\n"
                    + " ".join(body_words)
                ],
            }
        )
        article_ids, texts = frida_document_chunks(source)

        self.assertEqual(article_ids.tolist(), [42, 42, 42])
        self.assertTrue(all(text.startswith("Название статьи") for text in texts))
        self.assertIn("word174", texts[-1])
        self.assertLessEqual(len(texts[-1].split()), 98)

    def test_checkpoint_resume_uses_prompt_and_safe_batch(self) -> None:
        model = _FakeSentenceTransformer()
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "frida.npz"
            first = encode_checkpointed(
                model,
                ["one", "two", "three"],
                prompt_name="search_query",
                checkpoint_path=checkpoint,
                batch_size=1,
            )
            self.assertEqual([call[2] for call in model.calls], [1, 1, 1])
            self.assertTrue(all(call[1] == "search_query" for call in model.calls))

            model.calls.clear()
            resumed = encode_checkpointed(
                model,
                ["one", "two", "three"],
                prompt_name="search_query",
                checkpoint_path=checkpoint,
                batch_size=1,
            )
            self.assertEqual(model.calls, [])
            np.testing.assert_allclose(resumed, first)

    def test_length_sort_restores_original_order(self) -> None:
        model = _FakeSentenceTransformer()
        with tempfile.TemporaryDirectory() as temporary_directory:
            embeddings = encode_length_sorted(
                model,
                ["longest", "x", "medium"],
                prompt_name="search_document",
                checkpoint_path=Path(temporary_directory) / "frida.npz",
                batch_size=2,
            )
        self.assertEqual(model.calls[0][0], ["x", "medium"])
        self.assertGreater(embeddings[0, 0], embeddings[2, 0])
        self.assertGreater(embeddings[2, 0], embeddings[1, 0])


if __name__ == "__main__":
    unittest.main()
