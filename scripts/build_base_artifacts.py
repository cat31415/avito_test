from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from scripts.install_models import install_dense_model
from src.preprocessing import write_article_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
TOKEN_PATTERN = re.compile(r"[a-zа-яё0-9]+", flags=re.IGNORECASE)
RUSSIAN_WORD_PATTERN = re.compile(r"^[а-яё]+$", flags=re.IGNORECASE)
REQUIRED_INPUTS = ("articles.f", "calibration.f", "test.f")
TOP_CANDIDATES = 100
RRF_K = 60
MORPH = pymorphy3.MorphAnalyzer()


def require_private_inputs(data_dir: Path = DATA_DIR) -> None:
    missing = [name for name in REQUIRED_INPUTS if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing private task inputs in data/: " + ", ".join(missing)
        )


@lru_cache(maxsize=100_000)
def normalize_token(token: str) -> str:
    value = token.lower().replace("ё", "е")
    if RUSSIAN_WORD_PATTERN.fullmatch(value):
        return MORPH.parse(value)[0].normal_form.replace("ё", "е")
    return value


def tokenize_for_bm25(text: object) -> list[str]:
    return [
        normalize_token(token)
        for token in TOKEN_PATTERN.findall(str(text).lower())
        if len(token) > 1 or token.isdigit()
    ]


@lru_cache(maxsize=200_000)
def normalize_submission_token(token: str) -> str:
    """Match the tokenizer used when the approved test submission was built."""

    value = token.lower().replace("ё", "е")
    if value.isdigit():
        return value
    return MORPH.parse(value)[0].normal_form


def tokenize_for_submission_bm25(text: object) -> list[str]:
    return [
        normalize_submission_token(token)
        for token in TOKEN_PATTERN.findall(str(text).lower().replace("ё", "е"))
        if len(token) > 1 or token.isdigit()
    ]


def _load_or_encode(
    model: SentenceTransformer,
    texts: list[str],
    path: Path,
    *,
    batch_size: int,
) -> np.ndarray:
    if path.is_file():
        values = np.load(path)
        if len(values) == len(texts) and values.ndim == 2:
            return values.astype(np.float32)
        raise RuntimeError(f"Cached embeddings have the wrong shape: {path}")
    values = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    np.save(path, values)
    return values


def build_e5_embeddings(
    chunks: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    *,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model_dir = install_dense_model(project_root=PROJECT_ROOT)
    use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
    model_device = "cuda" if use_cuda else "cpu"
    model = SentenceTransformer(
        str(model_dir), device=model_device, local_files_only=True
    )
    model.max_seq_length = 512
    chunk_embeddings = _load_or_encode(
        model,
        ("passage: " + chunks["embedding_text"].astype(str)).tolist(),
        PROCESSED_DIR / "multilingual_e5_base_chunks.npy",
        batch_size=batch_size,
    )
    calibration_embeddings = _load_or_encode(
        model,
        ("query: " + calibration["query_text"].fillna("").astype(str)).tolist(),
        PROCESSED_DIR / "multilingual_e5_base_calibration.npy",
        batch_size=batch_size,
    )
    test_embeddings = _load_or_encode(
        model,
        ("query: " + test["query_text"].fillna("").astype(str)).tolist(),
        PROCESSED_DIR / "multilingual_e5_base_test.npy",
        batch_size=batch_size,
    )
    return chunk_embeddings, calibration_embeddings, test_embeddings


def aggregate_chunk_scores(
    scores: np.ndarray, chunk_article_ids: np.ndarray, top_k: int = TOP_CANDIDATES
) -> list[tuple[int, float]]:
    result: list[tuple[int, float]] = []
    seen: set[int] = set()
    for chunk_index in np.argsort(np.asarray(scores))[::-1]:
        article_id = int(chunk_article_ids[int(chunk_index)])
        if article_id in seen:
            continue
        seen.add(article_id)
        result.append((article_id, float(scores[int(chunk_index)])))
        if len(result) == top_k:
            break
    return result


def _rank_lookup(ranking: list[tuple[int, float]]) -> dict[int, tuple[int, float]]:
    return {
        int(article_id): (rank, float(score))
        for rank, (article_id, score) in enumerate(ranking, start=1)
    }


def _article_statistics(chunks: pd.DataFrame) -> pd.DataFrame:
    statistics = (
        chunks.assign(chunk_chars=chunks["embedding_text"].astype(str).str.len())
        .groupby("article_id", as_index=False)
        .agg(
            article_title=("article_title", "first"),
            chunk_count=("chunk_id", "count"),
            total_chunk_chars=("chunk_chars", "sum"),
            max_chunk_chars=("chunk_chars", "max"),
        )
    )
    statistics["title_chars"] = statistics["article_title"].fillna("").str.len()
    return statistics


def candidate_frame(
    queries: pd.DataFrame,
    rankings: tuple[
        list[list[tuple[int, float]]],
        list[list[tuple[int, float]]],
        list[list[tuple[int, float]]],
    ],
    article_statistics: pd.DataFrame,
    *,
    include_labels: bool,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labels = (
        [set(map(int, str(value).split())) for value in queries["ground_truth"]]
        if include_labels
        else [set() for _ in range(len(queries))]
    )
    for position, query in enumerate(queries.itertuples(index=False)):
        sources = [_rank_lookup(source[position]) for source in rankings]
        candidate_ids: list[int] = []
        seen: set[int] = set()
        for source in sources:
            for article_id in source:
                if article_id not in seen:
                    seen.add(article_id)
                    candidate_ids.append(article_id)
        query_rows: list[dict[str, object]] = []
        for article_id in candidate_ids:
            items = [source.get(article_id) for source in sources]
            found = [int(item is not None) for item in items]
            ranks = [
                item[0] if item is not None else TOP_CANDIDATES + 1 for item in items
            ]
            missing_score = np.nan if include_labels else 0.0
            scores = [item[1] if item is not None else missing_score for item in items]
            # Use ordinary left-to-right addition instead of built-in sum().
            # Python 3.12+ uses compensated float summation, while the original
            # notebooks accumulated RRF terms one at a time.  The distinction is
            # tiny, but it determines the order of an exact tie in the approved
            # submission.
            rrf_score = 0.0
            for present, rank in zip(found, ranks):
                if present:
                    rrf_score += 1.0 / (RRF_K + rank)

            row: dict[str, object] = {
                "query_id": int(query.query_id),
                "article_id": article_id,
                "bm25_rank": ranks[0],
                "bm25_score": scores[0],
                "bm25_found": found[0],
                "char_rank": ranks[1],
                "char_score": scores[1],
                "char_found": found[1],
                "dense_rank": ranks[2],
                "dense_score": scores[2],
                "dense_found": found[2],
                "retriever_count": sum(found),
                "rrf_score": rrf_score,
            }
            if include_labels:
                row["label"] = int(article_id in labels[position])
            query_rows.append(row)
        if include_labels:
            # Match the exploratory notebook: stable ties retain the union order
            # BM25 -> char TF-IDF -> E5.
            query_rows.sort(key=lambda row: -float(row["rrf_score"]))
        else:
            query_rows.sort(
                key=lambda row: (-float(row["rrf_score"]), int(row["article_id"]))
            )
        for rank, row in enumerate(query_rows, start=1):
            row["rrf_rank"] = rank
        rows.extend(query_rows)
    result = pd.DataFrame(rows).merge(
        article_statistics, on="article_id", how="left", validate="many_to_one"
    )
    if result[["query_id", "article_id"]].duplicated().any():
        raise RuntimeError("Candidate generation produced duplicate pairs")
    return result


def build_grouped_folds(
    calibration: pd.DataFrame, calibration_embeddings: np.ndarray
) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    char_matrix = vectorizer.fit_transform(calibration["query_text"].astype(str))
    char_similarity = (char_matrix @ char_matrix.T).toarray().astype(np.float32)
    dense_similarity = (calibration_embeddings @ calibration_embeddings.T).astype(
        np.float32
    )
    count = len(calibration)
    parent = np.arange(count)
    sizes = np.ones(count, dtype=np.int32)

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = int(parent[item])
        return item

    def union(first: int, second: int) -> None:
        first_root, second_root = root(first), root(second)
        if first_root == second_root:
            return
        if sizes[first_root] < sizes[second_root]:
            first_root, second_root = second_root, first_root
        parent[second_root] = first_root
        sizes[first_root] += sizes[second_root]

    pairs = np.argwhere(
        np.triu(
            (char_similarity >= 0.75)
            | ((char_similarity >= 0.55) & (dense_similarity >= 0.93)),
            k=1,
        )
    )
    for first, second in pairs:
        union(int(first), int(second))
    roots = np.asarray([root(position) for position in range(count)])
    mapping = {value: index for index, value in enumerate(np.unique(roots))}
    groups = np.asarray([mapping[value] for value in roots])
    folds = np.full(count, -1, dtype=np.int8)
    for fold, (_, validation) in enumerate(
        GroupKFold(n_splits=5).split(calibration, groups=groups)
    ):
        folds[validation] = fold
    result = calibration[["query_id", "query_text", "ground_truth"]].copy()
    result["query_group"] = groups
    result["fold"] = folds
    if result.groupby("query_group")["fold"].nunique().max() != 1:
        raise RuntimeError("Similar query groups leaked across folds")
    return result


def build_retrieval_artifacts(
    chunks: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    embeddings: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    chunk_embeddings, calibration_embeddings, test_embeddings = embeddings
    chunk_texts = chunks["embedding_text"].fillna("").astype(str).tolist()
    chunk_article_ids = chunks["article_id"].astype(int).to_numpy()
    calibration_bm25 = BM25Okapi(
        [tokenize_for_bm25(text) for text in chunk_texts], k1=1.5, b=0.75
    )
    # The submission notebook intentionally had a slightly broader lemmatizer
    # than the calibration notebook.  Keep both variants so a clean rebuild is
    # bit-for-bit compatible with the already approved answer.csv.
    test_bm25 = BM25Okapi(
        [tokenize_for_submission_bm25(text) for text in chunk_texts],
        k1=1.5,
        b=0.75,
    )
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    chunk_char = vectorizer.fit_transform(chunk_texts)
    statistics = _article_statistics(chunks)

    for name, queries, query_embeddings, labelled in (
        ("calibration", calibration, calibration_embeddings, True),
        ("test", test, test_embeddings, False),
    ):
        texts = queries["query_text"].fillna("").astype(str).tolist()
        bm25 = calibration_bm25 if labelled else test_bm25
        bm25_tokenizer = tokenize_for_bm25 if labelled else tokenize_for_submission_bm25
        bm25_rankings = [
            aggregate_chunk_scores(
                np.asarray(bm25.get_scores(bm25_tokenizer(text)), dtype=np.float32),
                chunk_article_ids,
            )
            for text in texts
        ]
        char_similarity = (vectorizer.transform(texts) @ chunk_char.T).toarray()
        char_rankings = [
            aggregate_chunk_scores(char_similarity[index], chunk_article_ids)
            for index in range(len(queries))
        ]
        dense_similarity = query_embeddings @ chunk_embeddings.T
        dense_rankings = [
            aggregate_chunk_scores(dense_similarity[index], chunk_article_ids)
            for index in range(len(queries))
        ]
        frame = candidate_frame(
            queries,
            (bm25_rankings, char_rankings, dense_rankings),
            statistics,
            include_labels=labelled,
        )
        frame.to_parquet(
            PROCESSED_DIR / f"{name}_retrieval_candidates.parquet", index=False
        )

    build_grouped_folds(calibration, calibration_embeddings).to_parquet(
        PROCESSED_DIR / "calibration_query_folds.parquet", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build private, derived retrieval artifacts from the supplied task data"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--rebuild-chunks",
        action="store_true",
        help="Rebuild article_chunks.parquet even when it already exists",
    )
    args = parser.parse_args()
    require_private_inputs()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = PROCESSED_DIR / "article_chunks.parquet"
    if args.rebuild_chunks or not chunks_path.is_file():
        chunks = write_article_chunks(DATA_DIR / "articles.f", chunks_path)
        print(f"wrote {chunks_path} ({len(chunks)} chunks)")
    else:
        chunks = pd.read_parquet(chunks_path)
        print(f"reusing {chunks_path} ({len(chunks)} chunks)")
    calibration = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")
    embeddings = build_e5_embeddings(
        chunks,
        calibration,
        test,
        batch_size=args.batch_size,
        device=args.device,
    )
    build_retrieval_artifacts(chunks, calibration, test, embeddings)
    print("base retrieval artifacts are ready")


if __name__ == "__main__":
    main()
