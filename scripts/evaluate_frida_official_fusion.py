from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.improved_ranker import (
    COOCCURRENCE_GREEDY_WEIGHT,
    FRIDA_OFFICIAL_WEIGHT,
    FUSION_K,
    ImprovedRanker,
    _average_precision,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TOP_K = 10
RARE_MEAN_FREQUENCY_MAX = 8.0


def parse_weights(raw_value: str) -> list[float]:
    weights = sorted({float(value.strip()) for value in raw_value.split(",")})
    if not weights or weights[0] < 0:
        raise ValueError("weights must contain non-negative values")
    return weights


def rare_query_ids(ranker: ImprovedRanker) -> set[int]:
    frequencies = Counter(
        article_id
        for relevant in ranker.calibration["relevant_ids"]
        for article_id in relevant
    )
    return {
        int(row.query_id)
        for row in ranker.calibration.itertuples(index=False)
        if float(np.mean([frequencies[article_id] for article_id in row.relevant_ids]))
        <= RARE_MEAN_FREQUENCY_MAX
    }


def greedy_prediction(
    rows: pd.DataFrame,
    score_column: str,
    ranker: ImprovedRanker,
    cooccurrence: np.ndarray,
    cooccurrence_weight: float,
) -> list[int]:
    article_ids = rows["article_id"].astype(int).to_numpy()
    article_positions = np.fromiter(
        (ranker.article_position[article_id] for article_id in article_ids),
        dtype=int,
        count=len(article_ids),
    )
    base_scores = rows[score_column].to_numpy(dtype=float)
    remaining = list(range(len(rows)))
    selected: list[int] = []

    while remaining and len(selected) < TOP_K:
        selection_scores = base_scores[remaining].copy()
        if selected:
            selection_scores += cooccurrence_weight * cooccurrence[
                np.ix_(article_positions[selected], article_positions[remaining])
            ].max(axis=0)
        best_index = remaining[int(np.argmax(selection_scores))]
        selected.append(best_index)
        remaining.remove(best_index)
    return article_ids[selected].tolist()


def metrics(
    predictions: dict[int, list[int]],
    ranker: ImprovedRanker,
    rare_ids: set[int],
) -> dict[str, float]:
    scores: dict[int, float] = {}
    for row in ranker.calibration.itertuples(index=False):
        query_id = int(row.query_id)
        scores[query_id] = _average_precision(
            predictions[query_id], row.relevant_ids
        )
    rare = [score for query_id, score in scores.items() if query_id in rare_ids]
    popular = [score for query_id, score in scores.items() if query_id not in rare_ids]
    return {
        "map": float(np.mean(list(scores.values()))),
        "popular_map": float(np.mean(popular)),
        "rare_map": float(np.mean(rare)),
        "proxy": 0.55 * float(np.mean(popular)) + 0.45 * float(np.mean(rare)),
    }


def standalone_predictions(scores: pd.DataFrame) -> dict[int, list[int]]:
    ordered = scores.sort_values(
        ["query_id", "frida_official_score", "article_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    return {
        int(query_id): rows["article_id"].astype(int).head(TOP_K).tolist()
        for query_id, rows in ordered.groupby("query_id", sort=False)
    }


def evaluate_weights(
    ranker: ImprovedRanker,
    oof: pd.DataFrame,
    frida_scores: pd.DataFrame,
    weights: list[float],
    cooccurrence_weights: list[float],
    rare_ids: set[int],
) -> pd.DataFrame:
    integrated_frida = "frida_official_component_rank" in oof.columns
    merged = oof.drop(
        columns=["frida_official_score", "frida_official_rank"],
        errors="ignore",
    ).merge(
        frida_scores[
            ["query_id", "article_id", "frida_official_score", "frida_official_rank"]
        ],
        on=["query_id", "article_id"],
        how="left",
        validate="one_to_one",
    )
    if merged[["frida_official_score", "frida_official_rank"]].isna().any().any():
        raise ValueError("FRIDA scores do not cover all OOF candidates")

    ordered = merged.sort_values(
        ["query_id", "frida_official_score", "rrf_rank", "article_id"],
        ascending=[True, False, True, True],
        kind="stable",
    )
    local_rank = ordered.groupby("query_id", sort=False).cumcount().add(1)
    merged.loc[ordered.index, "frida_local_rank"] = local_rank.to_numpy()
    merged["frida_rr"] = 1.0 / (FUSION_K + merged["frida_local_rank"])
    merged["base_score"] = merged["score"]
    if integrated_frida:
        merged["base_score"] -= FRIDA_OFFICIAL_WEIGHT * merged["frida_rr"]

    fold_statistics = {
        int(fold): ranker.build_statistics(np.flatnonzero(ranker.folds != fold))
        for fold in np.unique(ranker.folds)
    }
    rows: list[dict[str, float]] = []
    for cooccurrence_weight in cooccurrence_weights:
        for weight in weights:
            merged["trial_score"] = (
                merged["base_score"] + weight * merged["frida_rr"]
            )
            predictions: dict[int, list[int]] = {}
            fold_maps: dict[int, float] = {}
            for fold, fold_rows in merged.groupby("outer_fold", sort=True):
                statistics = fold_statistics[int(fold)]
                fold_predictions: dict[int, list[int]] = {}
                for query_id, query_rows in fold_rows.groupby("query_id", sort=False):
                    fold_predictions[int(query_id)] = greedy_prediction(
                        query_rows,
                        "trial_score",
                        ranker,
                        statistics.cooccurrence,
                        cooccurrence_weight,
                    )
                predictions.update(fold_predictions)
                fold_query_ids = set(map(int, fold_rows["query_id"].unique()))
                fold_maps[int(fold)] = float(
                    np.mean(
                        [
                            _average_precision(
                                fold_predictions[int(row.query_id)], row.relevant_ids
                            )
                            for row in ranker.calibration.itertuples(index=False)
                            if int(row.query_id) in fold_query_ids
                        ]
                    )
                )
            result = {
                "weight": weight,
                "cooccurrence_weight": cooccurrence_weight,
                **metrics(predictions, ranker, rare_ids),
            }
            result.update({f"fold_{fold}": score for fold, score in fold_maps.items()})
            rows.append(result)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate official FRIDA standalone and as leakage-safe OOF fusion"
    )
    parser.add_argument(
        "--weights",
        default="0,0.15,0.3,0.45,0.6,0.75,0.9,1.05,1.2,1.5",
    )
    parser.add_argument(
        "--cooccurrence-weights",
        default=str(COOCCURRENCE_GREEDY_WEIGHT),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ranker = ImprovedRanker()
    rare_ids = rare_query_ids(ranker)
    if len(rare_ids) != 57:
        raise RuntimeError(f"Rare bucket drifted: expected 57 queries, got {len(rare_ids)}")

    frida_scores = pd.read_parquet(
        PROCESSED_DIR / "frida_official_calibration.parquet"
    )
    standalone = metrics(
        standalone_predictions(frida_scores), ranker, rare_ids
    )
    print(
        "standalone FRIDA: "
        f"MAP={standalone['map']:.6f} "
        f"popular={standalone['popular_map']:.6f} "
        f"rare={standalone['rare_map']:.6f} "
        f"proxy={standalone['proxy']:.6f}"
    )

    sweep = evaluate_weights(
        ranker,
        pd.read_parquet(PROCESSED_DIR / "improved_ltr_oof.parquet"),
        frida_scores,
        parse_weights(args.weights),
        parse_weights(args.cooccurrence_weights),
        rare_ids,
    )
    sweep = sweep.sort_values(["proxy", "map"], ascending=False, kind="stable")
    output_path = PROCESSED_DIR / "frida_official_fusion_sweep.csv"
    sweep.to_csv(output_path, index=False)
    print(sweep.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
