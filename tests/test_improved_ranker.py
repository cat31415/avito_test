from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.improved_ranker import (
    ImprovedRanker,
    RETRIEVAL_FEATURES,
    SUPERVISED_FEATURES,
    _average_precision,
    validate_submission,
)


ROOT = Path(__file__).resolve().parent.parent


class ImprovedRankerTests(unittest.TestCase):
    def test_average_precision_uses_all_relevant_articles(self) -> None:
        prediction = [10, 30, 20, 40]
        relevant = [10, 20]

        # Hits at ranks 1 and 3: (1/1 + 2/3) / 2.
        self.assertTrue(
            np.isclose(_average_precision(prediction, relevant), 5 / 6)
        )

    def test_generated_submission_is_valid(self) -> None:
        answer = pd.read_csv(ROOT / "answer.csv")
        test = pd.read_feather(ROOT / "data" / "test.f")
        article_ids = pd.read_feather(ROOT / "data" / "articles.f")[
            "article_id"
        ].to_numpy()

        validate_submission(answer, test, article_ids)
        self.assertEqual(len(answer), 500)

    def test_feature_building_preserves_saved_retrieval_features(self) -> None:
        ranker = ImprovedRanker.__new__(ImprovedRanker)
        original = {
            column: float(position + 1)
            for position, column in enumerate(RETRIEVAL_FEATURES)
        }
        ranker.calibration_candidates = pd.DataFrame(
            [{"query_id": 1, "article_id": 100, **original}]
        )
        ranker.test_candidates = ranker.calibration_candidates.copy()
        ranker.calibration = pd.DataFrame({"query_id": [1]})
        ranker.test = ranker.calibration.copy()
        ranker.folds = np.array([0])
        ranker._supervised_features = lambda *_args, **_kwargs: np.zeros(
            (1, len(SUPERVISED_FEATURES)), dtype=np.float32
        )

        frame = ranker.feature_frame_for_queries(
            np.array([0]), object(), is_test=False
        )

        for column, expected in original.items():
            self.assertEqual(float(frame.iloc[0][column]), expected)


if __name__ == "__main__":
    unittest.main()
