from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

RRF_K = 10
TOP_K = 10
KNN_NEIGHBORS = 20

# Rounded weights selected on grouped OOF.  A small RRF constant makes the
# fusion reward agreement at the very top, which is exactly what MAP@10 needs.
FUSION_K = 3
MODEL_WEIGHT = 1.70
RAW_WEIGHT = 0.05
KNN_WEIGHT = 1.75
PROTOTYPE_WEIGHT = 1.50
DENSE_WEIGHT = 0.65
BM25_WEIGHT = 1.15
MINI_FRIDA_WEIGHT = 0.95
FRIDA_OFFICIAL_WEIGHT = 0.255
USER_BGE_WEIGHT = 0.40
NOVEL_RAW_WEIGHT = 0.60

# After the first article is selected, promote articles that were relevant
# together with any already selected article.  The statistic is built only
# from the corresponding training split, so the post-ranking stays leakage-safe.
COOCCURRENCE_GREEDY_WEIGHT = 0.25

RETRIEVAL_FEATURES = [
    "bm25_score",
    "bm25_rank",
    "bm25_found",
    "char_score",
    "char_rank",
    "char_found",
    "dense_score",
    "dense_rank",
    "dense_found",
    "retriever_count",
    "rrf_score",
    "rrf_rank",
    "chunk_count",
    "total_chunk_chars",
    "max_chunk_chars",
    "title_chars",
]

SUPERVISED_FEATURES = [
    "knn_score",
    "knn_rr",
    "knn_found",
    "prior_log",
    "prior_rr",
    "article_seen",
    "prototype_similarity",
    "prototype_rr",
    "prototype_exists",
    "retrieval_count_log",
    "retrieval_lift",
    "cooccurrence_top1",
    "cooccurrence_top3",
    "nearest_char",
    "nearest_dense",
    "prototype_confidence",
    "novelty_gate",
    "gated_prior_rr",
    "gated_prototype_rr",
    "novelty_rrf_rr",
]

FEATURES = RETRIEVAL_FEATURES + SUPERVISED_FEATURES


def _parse_ids(value: object) -> list[int]:
    return [int(item) for item in str(value).split()]


def _ranks_desc(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ranks = np.full(len(values), 10_000, dtype=np.int16)
    indices = np.arange(len(values)) if mask is None else np.flatnonzero(mask)
    order = indices[np.argsort(-values[indices], kind="stable")]
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int16)
    return ranks


def _average_precision(prediction: Iterable[int], relevant: Iterable[int]) -> float:
    relevant_set = set(relevant)
    hits = 0
    score = 0.0
    for rank, article_id in enumerate(list(prediction)[:TOP_K], start=1):
        if int(article_id) in relevant_set:
            hits += 1
            score += hits / rank
    return score / min(len(relevant_set), TOP_K)


@dataclass
class LabelStatistics:
    train_positions: np.ndarray
    prior: np.ndarray
    prior_rank: np.ndarray
    prototype: np.ndarray
    retrieval_count: np.ndarray
    lift: np.ndarray
    cooccurrence: np.ndarray


class ImprovedRanker:
    """Nested target-statistics LTR on top of the saved label-free retrievers.

    Every label-derived feature for a query is built without that query's group.
    This keeps query kNN, priors, prototypes and co-occurrence honest in OOF
    evaluation while allowing all 500 labelled queries to be used at inference.
    """

    def __init__(self) -> None:
        self.calibration = pd.read_feather(DATA_DIR / "calibration.f")
        self.calibration["relevant_ids"] = self.calibration["ground_truth"].map(
            _parse_ids
        )
        self.test = pd.read_feather(DATA_DIR / "test.f")

        articles = pd.read_feather(DATA_DIR / "articles.f")
        self.article_ids = np.sort(articles["article_id"].astype(int).to_numpy())
        self.article_position = {
            int(article_id): position
            for position, article_id in enumerate(self.article_ids)
        }

        fold_data = pd.read_parquet(PROCESSED_DIR / "calibration_query_folds.parquet")
        fold_map = fold_data.set_index("query_id")["fold"]
        self.folds = fold_map.loc[self.calibration["query_id"]].to_numpy(dtype=int)

        self.calibration_candidates = pd.read_parquet(
            PROCESSED_DIR / "calibration_retrieval_candidates.parquet"
        )
        self.test_candidates = pd.read_parquet(
            PROCESSED_DIR / "test_retrieval_candidates.parquet"
        )
        self.calibration_candidates = self._merge_extra_dense(
            self.calibration_candidates, "calibration"
        )
        self.test_candidates = self._merge_extra_dense(self.test_candidates, "test")

        self.calibration_embeddings = np.load(
            PROCESSED_DIR / "multilingual_e5_base_calibration.npy"
        ).astype(np.float32)
        self.test_embeddings = np.load(
            PROCESSED_DIR / "multilingual_e5_base_test.npy"
        ).astype(np.float32)
        self.calibration_embeddings /= np.maximum(
            np.linalg.norm(self.calibration_embeddings, axis=1, keepdims=True), 1e-12
        )
        self.test_embeddings /= np.maximum(
            np.linalg.norm(self.test_embeddings, axis=1, keepdims=True), 1e-12
        )

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        calibration_char = vectorizer.fit_transform(
            self.calibration["query_text"].fillna("").astype(str)
        )
        test_char = vectorizer.transform(self.test["query_text"].fillna("").astype(str))
        self.calibration_char_similarity = (
            (calibration_char @ calibration_char.T).toarray().astype(np.float32)
        )
        self.test_char_similarity = (
            (test_char @ calibration_char.T).toarray().astype(np.float32)
        )
        self.calibration_dense_similarity = (
            self.calibration_embeddings @ self.calibration_embeddings.T
        ).astype(np.float32)
        self.test_dense_similarity = (
            self.test_embeddings @ self.calibration_embeddings.T
        ).astype(np.float32)

        self.query_id_to_position = {
            int(query_id): position
            for position, query_id in enumerate(self.calibration["query_id"])
        }
        self.test_id_to_position = {
            int(query_id): position
            for position, query_id in enumerate(self.test["query_id"])
        }
        self.retrieval_rank_matrix = self._build_retrieval_rank_matrix()

    @staticmethod
    def _merge_extra_dense(candidates: pd.DataFrame, split: str) -> pd.DataFrame:
        merged = candidates
        for prefix in ("rubert_mini_frida", "frida_official", "user_bge_m3"):
            columns = [
                "query_id",
                "article_id",
                f"{prefix}_score",
                f"{prefix}_rank",
            ]
            extra = pd.read_parquet(
                PROCESSED_DIR / f"{prefix}_{split}.parquet",
                columns=columns,
            )
            merged = merged.merge(
                extra,
                on=["query_id", "article_id"],
                how="left",
                validate="one_to_one",
            )
            if merged[columns[2:]].isna().any().any():
                raise ValueError(f"Missing {prefix} scores for {split}")
        return merged

    def _build_retrieval_rank_matrix(self) -> np.ndarray:
        matrix = np.full(
            (len(self.calibration), len(self.article_ids)), 10_000, dtype=np.int16
        )
        for query_id, rows in self.calibration_candidates.groupby(
            "query_id", sort=False
        ):
            query_position = self.query_id_to_position[int(query_id)]
            ordered = rows.sort_values(["rrf_rank", "article_id"], kind="stable")[
                "article_id"
            ].astype(int)
            for rank, article_id in enumerate(ordered, start=1):
                matrix[query_position, self.article_position[article_id]] = rank
        return matrix

    def build_statistics(self, train_positions: np.ndarray) -> LabelStatistics:
        article_count = len(self.article_ids)
        prior = np.zeros(article_count, dtype=np.float32)
        prototype = np.zeros(
            (article_count, self.calibration_embeddings.shape[1]), dtype=np.float32
        )
        cooccurrence_count = np.zeros((article_count, article_count), dtype=np.float32)

        for query_position in train_positions:
            relevant = self.calibration.iloc[int(query_position)]["relevant_ids"]
            positions = [
                self.article_position[int(article_id)] for article_id in relevant
            ]
            for article_position in positions:
                prior[article_position] += 1.0
                prototype[article_position] += self.calibration_embeddings[
                    query_position
                ]
            for first in positions:
                for second in positions:
                    if first != second:
                        cooccurrence_count[first, second] += 1.0

        exists = prior > 0
        prototype[exists] /= prior[exists, None]
        prototype[exists] /= np.maximum(
            np.linalg.norm(prototype[exists], axis=1, keepdims=True), 1e-12
        )

        retrieval_count = np.sum(
            self.retrieval_rank_matrix[train_positions] <= 50, axis=0
        ).astype(np.float32)
        lift = (prior + 0.5) / (retrieval_count + 1.0)
        cooccurrence = cooccurrence_count / (prior[:, None] + 1.0)

        return LabelStatistics(
            train_positions=np.asarray(train_positions, dtype=int),
            prior=prior,
            prior_rank=_ranks_desc(prior, exists),
            prototype=prototype,
            retrieval_count=retrieval_count,
            lift=lift,
            cooccurrence=cooccurrence,
        )

    def _query_similarities(
        self, query_position: int, *, is_test: bool, train_positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if is_test:
            char = self.test_char_similarity[query_position, train_positions]
            dense = self.test_dense_similarity[query_position, train_positions]
        else:
            char = self.calibration_char_similarity[query_position, train_positions]
            dense = self.calibration_dense_similarity[query_position, train_positions]
        return np.asarray(char), np.asarray(dense)

    def _query_embedding(self, query_position: int, *, is_test: bool) -> np.ndarray:
        return (
            self.test_embeddings[query_position]
            if is_test
            else self.calibration_embeddings[query_position]
        )

    def _supervised_features(
        self,
        query_position: int,
        candidate_article_ids: np.ndarray,
        candidate_rrf_ranks: np.ndarray,
        statistics: LabelStatistics,
        *,
        is_test: bool,
    ) -> np.ndarray:
        candidate_positions = np.fromiter(
            (
                self.article_position[int(article_id)]
                for article_id in candidate_article_ids
            ),
            dtype=int,
            count=len(candidate_article_ids),
        )
        train_positions = statistics.train_positions

        char_scores, dense_scores = self._query_similarities(
            query_position, is_test=is_test, train_positions=train_positions
        )
        char_normalized = char_scores / max(float(char_scores.max()), 1e-8)
        dense_range = float(dense_scores.max() - dense_scores.min())
        dense_normalized = (
            (dense_scores - dense_scores.min()) / dense_range
            if dense_range > 1e-8
            else np.zeros_like(dense_scores)
        )
        combined = 0.5 * char_normalized + 0.5 * dense_normalized
        neighbour_order = np.argsort(-combined, kind="stable")[:KNN_NEIGHBORS]

        knn_scores = np.zeros(len(self.article_ids), dtype=np.float32)
        for neighbour_rank, local_position in enumerate(neighbour_order, start=1):
            train_position = int(train_positions[local_position])
            relevant = self.calibration.iloc[train_position]["relevant_ids"]
            weight = (
                float(combined[local_position]) ** 2
                / np.log2(neighbour_rank + 1)
                / len(relevant)
            )
            for article_id in relevant:
                knn_scores[self.article_position[int(article_id)]] += weight
        knn_exists = knn_scores > 0
        knn_rank = _ranks_desc(knn_scores, knn_exists)

        query_embedding = self._query_embedding(query_position, is_test=is_test)
        prototype_scores = statistics.prototype @ query_embedding
        prototype_exists = statistics.prior > 0
        prototype_rank = _ranks_desc(prototype_scores, prototype_exists)
        prototype_confidence = float(prototype_scores[prototype_exists].max())
        novelty_gate = float(
            np.clip((prototype_confidence - 0.90) / (0.94 - 0.90), 0.0, 1.0)
        )

        anchor_order = np.argsort(candidate_rrf_ranks, kind="stable")[:3]
        anchor_positions = candidate_positions[anchor_order]
        anchor_weights = np.array([1.0, 0.5, 0.33], dtype=np.float32)[
            : len(anchor_positions)
        ]
        anchor_weights /= anchor_weights.sum()

        cooccurrence_top1 = statistics.cooccurrence[
            anchor_positions[0], candidate_positions
        ].copy()
        cooccurrence_top1[candidate_positions == anchor_positions[0]] = 0.0
        cooccurrence_top3 = np.zeros(len(candidate_positions), dtype=np.float32)
        for weight, anchor_position in zip(anchor_weights, anchor_positions):
            values = statistics.cooccurrence[
                anchor_position, candidate_positions
            ].copy()
            values[candidate_positions == anchor_position] = 0.0
            cooccurrence_top3 += weight * values

        prior_rr = np.where(
            statistics.prior_rank[candidate_positions] < 10_000,
            1.0 / (RRF_K + statistics.prior_rank[candidate_positions]),
            0.0,
        )
        prototype_rr = np.where(
            prototype_rank[candidate_positions] < 10_000,
            1.0 / (RRF_K + prototype_rank[candidate_positions]),
            0.0,
        )
        knn_rr = np.where(
            knn_rank[candidate_positions] < 10_000,
            1.0 / (RRF_K + knn_rank[candidate_positions]),
            0.0,
        )
        novelty_rrf_rr = (1.0 - novelty_gate) / (RRF_K + candidate_rrf_ranks)

        return np.column_stack(
            [
                knn_scores[candidate_positions],
                knn_rr,
                knn_exists[candidate_positions].astype(np.float32),
                np.log1p(statistics.prior[candidate_positions]),
                prior_rr,
                prototype_exists[candidate_positions].astype(np.float32),
                prototype_scores[candidate_positions],
                prototype_rr,
                prototype_exists[candidate_positions].astype(np.float32),
                np.log1p(statistics.retrieval_count[candidate_positions]),
                statistics.lift[candidate_positions],
                cooccurrence_top1,
                cooccurrence_top3,
                np.full(len(candidate_positions), float(char_scores.max())),
                np.full(len(candidate_positions), float(dense_scores.max())),
                np.full(len(candidate_positions), prototype_confidence),
                np.full(len(candidate_positions), novelty_gate),
                novelty_gate * prior_rr,
                novelty_gate * prototype_rr,
                novelty_rrf_rr,
            ]
        ).astype(np.float32)

    def feature_frame_for_queries(
        self,
        query_positions: np.ndarray,
        statistics_by_fold: dict[int, LabelStatistics] | LabelStatistics,
        *,
        is_test: bool,
    ) -> pd.DataFrame:
        candidates = self.test_candidates if is_test else self.calibration_candidates
        query_ids = self.test["query_id"] if is_test else self.calibration["query_id"]
        frames: list[pd.DataFrame] = []

        for query_position in query_positions:
            query_id = int(query_ids.iloc[int(query_position)])
            rows = candidates[candidates["query_id"] == query_id].copy()
            rows = rows.sort_values(["rrf_rank", "article_id"], kind="stable")
            if isinstance(statistics_by_fold, dict):
                statistics = statistics_by_fold[int(self.folds[query_position])]
            else:
                statistics = statistics_by_fold
            supervised = self._supervised_features(
                int(query_position),
                rows["article_id"].astype(int).to_numpy(),
                rows["rrf_rank"].to_numpy(dtype=np.int16),
                statistics,
                is_test=is_test,
            )
            for column, values in zip(SUPERVISED_FEATURES, supervised.T):
                rows[column] = values
            frames.append(rows)

        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _model(seed: int) -> CatBoostRanker:
        return CatBoostRanker(
            loss_function="YetiRank",
            eval_metric="MAP:top=10",
            iterations=350,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=5.0,
            random_strength=0.5,
            random_seed=seed,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )

    @staticmethod
    def _fit(model: CatBoostRanker, frame: pd.DataFrame) -> CatBoostRanker:
        ordered = frame.sort_values(["query_id", "rrf_rank"], kind="stable")
        pool = Pool(
            ordered[FEATURES],
            label=ordered["label"],
            group_id=ordered["query_id"],
            feature_names=FEATURES,
        )
        return model.fit(pool)

    @staticmethod
    def _reciprocal_rank(rank: pd.Series) -> pd.Series:
        return 1.0 / (FUSION_K + rank.astype(float))

    @classmethod
    def _score(cls, model: CatBoostRanker, frame: pd.DataFrame) -> pd.DataFrame:
        scored = frame.copy()
        if "model_score" not in scored:
            scored["model_score"] = model.predict(scored[FEATURES])

        # Turn every heterogeneous component into a rank before fusion.  This
        # avoids mixing incomparable CatBoost margins, cosine similarities and
        # BM25 scores, while retaining their complementary ordering.
        rank_specs = {
            "model_component_rank": ("model_score", False),
            "knn_component_rank": ("knn_score", False),
            "prototype_component_rank": ("prototype_similarity", False),
            "dense_component_rank": ("dense_rank", True),
            "mini_frida_component_rank": ("rubert_mini_frida_score", False),
            "frida_official_component_rank": ("frida_official_score", False),
            "user_bge_component_rank": ("user_bge_m3_score", False),
            "bm25_component_rank": ("bm25_rank", True),
        }
        for output_column, (source_column, ascending) in rank_specs.items():
            ordered = scored.sort_values(
                ["query_id", source_column, "rrf_rank", "article_id"],
                ascending=[True, ascending, True, True],
                kind="stable",
            )
            ranks = ordered.groupby("query_id", sort=False).cumcount().add(1)
            scored.loc[ordered.index, output_column] = ranks.to_numpy()

        model_rr = cls._reciprocal_rank(scored["model_component_rank"])
        raw_rr = cls._reciprocal_rank(scored["rrf_rank"])
        knn_rr = (
            cls._reciprocal_rank(scored["knn_component_rank"]) * scored["knn_found"]
        )
        prototype_rr = cls._reciprocal_rank(scored["prototype_component_rank"])
        dense_rr = cls._reciprocal_rank(scored["dense_component_rank"])
        mini_frida_rr = cls._reciprocal_rank(scored["mini_frida_component_rank"])
        frida_official_rr = cls._reciprocal_rank(
            scored["frida_official_component_rank"]
        )
        user_bge_rr = cls._reciprocal_rank(scored["user_bge_component_rank"])
        bm25_rr = cls._reciprocal_rank(scored["bm25_component_rank"])
        gate = scored["novelty_gate"]

        scored["score"] = (
            MODEL_WEIGHT * model_rr
            + RAW_WEIGHT * raw_rr
            + gate * (KNN_WEIGHT * knn_rr + PROTOTYPE_WEIGHT * prototype_rr)
            + DENSE_WEIGHT * dense_rr
            + MINI_FRIDA_WEIGHT * mini_frida_rr
            + FRIDA_OFFICIAL_WEIGHT * frida_official_rr
            + USER_BGE_WEIGHT * user_bge_rr
            + BM25_WEIGHT * bm25_rr
            + (1.0 - gate) * NOVEL_RAW_WEIGHT * raw_rr
        )
        return scored

    def _predict(
        self,
        model: CatBoostRanker,
        frame: pd.DataFrame,
        statistics: LabelStatistics,
    ) -> dict[int, list[int]]:
        scored = self._score(model, frame).sort_values(
            ["query_id", "rrf_rank", "article_id"], kind="stable"
        )
        predictions: dict[int, list[int]] = {}

        for query_id, rows in scored.groupby("query_id", sort=False):
            candidate_article_ids = rows["article_id"].astype(int).to_numpy()
            candidate_positions = np.fromiter(
                (
                    self.article_position[int(article_id)]
                    for article_id in candidate_article_ids
                ),
                dtype=int,
                count=len(candidate_article_ids),
            )
            base_scores = rows["score"].to_numpy(dtype=float)
            remaining = list(range(len(rows)))
            selected: list[int] = []

            while remaining and len(selected) < TOP_K:
                if selected:
                    cooccurrence_bonus = statistics.cooccurrence[
                        np.ix_(
                            candidate_positions[selected],
                            candidate_positions[remaining],
                        )
                    ].max(axis=0)
                    selection_scores = (
                        base_scores[remaining]
                        + COOCCURRENCE_GREEDY_WEIGHT * cooccurrence_bonus
                    )
                else:
                    selection_scores = base_scores[remaining]

                best_index = remaining[int(np.argmax(selection_scores))]
                selected.append(best_index)
                remaining.remove(best_index)

            predictions[int(query_id)] = candidate_article_ids[selected].tolist()

        return predictions

    def evaluate(self) -> tuple[float, pd.DataFrame]:
        predictions: dict[int, list[int]] = {}
        fold_rows: list[dict[str, float | int]] = []
        scored_frames: list[pd.DataFrame] = []
        all_positions = np.arange(len(self.calibration))

        for outer_fold in sorted(np.unique(self.folds)):
            validation_positions = all_positions[self.folds == outer_fold]
            training_positions = all_positions[self.folds != outer_fold]

            inner_statistics = {
                int(inner_fold): self.build_statistics(
                    all_positions[
                        (self.folds != outer_fold) & (self.folds != inner_fold)
                    ]
                )
                for inner_fold in np.unique(self.folds[training_positions])
            }
            training_frame = self.feature_frame_for_queries(
                training_positions, inner_statistics, is_test=False
            )
            validation_statistics = self.build_statistics(training_positions)
            validation_frame = self.feature_frame_for_queries(
                validation_positions, validation_statistics, is_test=False
            )

            model = self._fit(self._model(10_000 + int(outer_fold)), training_frame)
            validation_frame = self._score(model, validation_frame)
            validation_frame["outer_fold"] = int(outer_fold)
            scored_frames.append(validation_frame)
            fold_predictions = self._predict(
                model, validation_frame, validation_statistics
            )
            predictions.update(fold_predictions)

            fold_scores = [
                _average_precision(
                    fold_predictions[int(self.calibration.iloc[position]["query_id"])],
                    self.calibration.iloc[position]["relevant_ids"],
                )
                for position in validation_positions
            ]
            fold_rows.append(
                {
                    "fold": int(outer_fold),
                    "queries": len(validation_positions),
                    "MAP@10": float(np.mean(fold_scores)),
                }
            )
            print(f"fold {outer_fold}: MAP@10={np.mean(fold_scores):.6f}")

        scores = [
            _average_precision(predictions[int(row.query_id)], row.relevant_ids)
            for row in self.calibration.itertuples(index=False)
        ]
        pd.concat(scored_frames, ignore_index=True).to_parquet(
            PROCESSED_DIR / "improved_ltr_oof.parquet", index=False
        )
        return float(np.mean(scores)), pd.DataFrame(fold_rows)

    def fit_predict(self) -> pd.DataFrame:
        all_positions = np.arange(len(self.calibration))
        statistics_by_fold = {
            int(fold): self.build_statistics(all_positions[self.folds != fold])
            for fold in np.unique(self.folds)
        }
        training_frame = self.feature_frame_for_queries(
            all_positions, statistics_by_fold, is_test=False
        )
        model = self._fit(self._model(42), training_frame)

        full_statistics = self.build_statistics(all_positions)
        test_frame = self.feature_frame_for_queries(
            np.arange(len(self.test)), full_statistics, is_test=True
        )
        predictions = self._predict(model, test_frame, full_statistics)
        return pd.DataFrame(
            {
                "query_id": self.test["query_id"].astype(int),
                "answer": [
                    " ".join(map(str, predictions[int(query_id)]))
                    for query_id in self.test["query_id"]
                ],
            }
        )


def validate_submission(
    answer: pd.DataFrame, test: pd.DataFrame, article_ids: np.ndarray
) -> None:
    assert list(answer.columns) == ["query_id", "answer"]
    assert answer["query_id"].tolist() == test["query_id"].astype(int).tolist()
    assert answer["query_id"].is_unique
    valid_ids = set(map(int, article_ids))
    for value in answer["answer"]:
        ids = _parse_ids(value)
        assert len(ids) == TOP_K
        assert len(ids) == len(set(ids))
        assert set(ids) <= valid_ids
