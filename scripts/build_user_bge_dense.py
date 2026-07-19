from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "1200")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from scripts.build_qwen3_dense import article_scores
from scripts.install_models import normalize_proxy_environment
from scripts.safe_onnx_encoder import OnnxSentenceEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_REPO_ID = "skatzR/USER-BGE-M3-ONNX-INT8"
MODEL_REVISION = "4c89cf5351b21965791ef223c6d2f8d045474be0"
MODEL_DIR = PROJECT_ROOT / "models" / "user-bge-m3-int8-onnx"
MODEL_FILE = "model_quantized.onnx"
MODEL_PATH = MODEL_DIR / MODEL_FILE
MODEL_PREFIX = "user_bge_m3"
SAFE_BATCH_SIZE = 4
MODEL_FILES = [
    "config.json",
    MODEL_FILE,
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def install_model() -> Path:
    if MODEL_PATH.is_file():
        return MODEL_DIR
    normalize_proxy_environment()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO_ID,
        revision=MODEL_REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=MODEL_FILES,
        max_workers=1,
    )
    missing = [path for path in MODEL_FILES if not (MODEL_DIR / path).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete USER-bge-m3 download: {missing}")
    return MODEL_DIR


def save_scores(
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


def encode_length_sorted(
    encoder: OnnxSentenceEncoder,
    texts: list[str],
    checkpoint_path: Path,
) -> np.ndarray:
    # Dynamic padding is substantially cheaper when similar-length chunks share
    # a batch. Restore the original row order before computing article scores.
    order = np.argsort(np.fromiter(map(len, texts), dtype=np.int32), kind="stable")
    sorted_embeddings = encoder.encode(
        [texts[int(position)] for position in order],
        prefix="",
        checkpoint_path=checkpoint_path,
        batch_size=SAFE_BATCH_SIZE,
    )
    embeddings = np.empty_like(sorted_embeddings)
    embeddings[order] = sorted_embeddings
    return embeddings


def main() -> None:
    model_dir = install_model()
    encoder = OnnxSentenceEncoder(
        model_dir,
        model_file=MODEL_FILE,
        namespace=MODEL_PREFIX,
    )
    chunks = pd.read_parquet(PROCESSED_DIR / "article_chunks.parquet")
    calibration = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")

    chunk_article_ids = chunks["article_id"].astype(int).to_numpy()
    article_ids = np.sort(np.unique(chunk_article_ids))
    chunk_embeddings = encode_length_sorted(
        encoder,
        chunks["embedding_text"].fillna("").astype(str).tolist(),
        PROCESSED_DIR / f"{MODEL_PREFIX}_chunks.checkpoint.npz",
    )

    for split, queries in (("calibration", calibration), ("test", test)):
        query_embeddings = encode_length_sorted(
            encoder,
            queries["query_text"].fillna("").astype(str).tolist(),
            PROCESSED_DIR / f"{MODEL_PREFIX}_{split}.checkpoint.npz",
        )
        scores, ranks = article_scores(
            query_embeddings,
            chunk_embeddings,
            chunk_article_ids,
            article_ids,
        )
        save_scores(
            queries["query_id"].to_numpy(),
            article_ids,
            scores,
            ranks,
            split,
        )


if __name__ == "__main__":
    main()
