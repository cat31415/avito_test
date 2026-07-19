from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from scripts.install_models import normalize_proxy_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_REPO_ID = "sergeyzh/rubert-mini-frida"
MODEL_REVISION = "32a82388a9f99c99eca74494731f7ee6e9a9fe3a"
MODEL_DIR = PROJECT_ROOT / "models" / "rubert-mini-frida"
MODEL_MARKER = MODEL_DIR / "modules.json"
MODEL_PREFIX = "rubert_mini_frida"


def install_model() -> Path:
    if MODEL_MARKER.is_file():
        return MODEL_DIR

    normalize_proxy_environment()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO_ID,
        revision=MODEL_REVISION,
        local_dir=MODEL_DIR,
        max_workers=1,
    )
    if not MODEL_MARKER.is_file():
        raise RuntimeError(f"Incomplete model download: {MODEL_DIR}")
    return MODEL_DIR


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    *,
    prompt: str,
) -> np.ndarray:
    return model.encode(
        texts,
        prompt=prompt,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)


def article_scores(
    query_embeddings: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunk_article_ids: np.ndarray,
    article_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = query_embeddings @ chunk_embeddings.T
    scores = np.full((len(query_embeddings), len(article_ids)), -1.0, dtype=np.float32)

    for article_position, article_id in enumerate(article_ids):
        chunk_mask = chunk_article_ids == article_id
        if chunk_mask.any():
            scores[:, article_position] = similarities[:, chunk_mask].max(axis=1)

    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    ranks[np.arange(len(query_embeddings))[:, None], order] = np.arange(
        1, len(article_ids) + 1, dtype=np.int16
    )
    return scores, ranks


def save_query_article_scores(
    query_ids: np.ndarray,
    article_ids: np.ndarray,
    scores: np.ndarray,
    ranks: np.ndarray,
    split: str,
) -> None:
    frame = pd.DataFrame(
        {
            "query_id": np.repeat(query_ids.astype(np.int64), len(article_ids)),
            "article_id": np.tile(article_ids.astype(np.int64), len(query_ids)),
            f"{MODEL_PREFIX}_score": scores.ravel(),
            f"{MODEL_PREFIX}_rank": ranks.ravel(),
        }
    )
    path = PROCESSED_DIR / f"{MODEL_PREFIX}_{split}.parquet"
    frame.to_parquet(path, index=False)
    print(f"wrote {path} ({len(frame)} rows)")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = install_model()
    model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)
    model.max_seq_length = 512

    chunks = pd.read_parquet(PROCESSED_DIR / "article_chunks.parquet")
    articles = pd.read_feather(DATA_DIR / "articles.f")
    calibration = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")

    article_ids = np.sort(articles["article_id"].astype(int).to_numpy())
    chunk_article_ids = chunks["article_id"].astype(int).to_numpy()
    chunk_embeddings = encode_texts(
        model,
        chunks["embedding_text"].fillna("").astype(str).tolist(),
        prompt="search_document: ",
    )

    for split, queries in (("calibration", calibration), ("test", test)):
        query_embeddings = encode_texts(
            model,
            queries["query_text"].fillna("").astype(str).tolist(),
            prompt="search_query: ",
        )
        scores, ranks = article_scores(
            query_embeddings,
            chunk_embeddings,
            chunk_article_ids,
            article_ids,
        )
        save_query_article_scores(
            queries["query_id"].to_numpy(),
            article_ids,
            scores,
            ranks,
            split,
        )


if __name__ == "__main__":
    main()
