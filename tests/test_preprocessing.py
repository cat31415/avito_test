from __future__ import annotations

import unittest

import pandas as pd

from src.preprocessing import build_article_chunks, html_to_sections


class PreprocessingTests(unittest.TestCase):
    def test_html_sections_preserve_headings_lists_and_tables(self) -> None:
        sections = html_to_sections(
            "<h2>Доставка</h2><p>Первый шаг</p>"
            "<ul><li>Пункт один</li><li>Пункт два</li></ul>"
            "<table><tr><th>Срок</th><td>День</td></tr></table>",
            "Помощь",
        )
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0]["section_title"], "Доставка")
        self.assertIn("Пункт один\nПункт два", sections[0]["section_text"])
        self.assertIn("Срок | День", sections[0]["section_text"])

    def test_chunk_builder_is_deterministic_and_keeps_article_ids(self) -> None:
        articles = pd.DataFrame(
            {
                "article_id": [10, 20],
                "title": ["Первая", "Вторая"],
                "body": ["<p>Короткий текст</p>", "<p>Другой текст</p>"],
            }
        )
        first = build_article_chunks(articles)
        second = build_article_chunks(articles)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["article_id"].tolist(), [10, 20])


if __name__ == "__main__":
    unittest.main()
