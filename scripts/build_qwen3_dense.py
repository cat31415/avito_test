from __future__ import annotations

import hashlib
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "1200")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from scripts.install_models import normalize_proxy_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_REPO_ID = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
MODEL_DIR = PROJECT_ROOT / "models" / "qwen3-embedding-0.6b-onnx"
MODEL_PATH = MODEL_DIR / "onnx" / "model_int8.onnx"
MODEL_PREFIX = "qwen3_embedding_06b"
DEFAULT_BATCH_SIZE = 1
MAX_LENGTH = 512
CHECKPOINT_EVERY = 8
QUERY_INSTRUCTION = (
    "Instruct: Given a Russian customer support question, retrieve Avito "
    "help-center passages that answer it\nQuery: "
)
MODEL_FILES = [
    "added_tokens.json",
    "config.json",
    "merges.txt",
    "onnx/model_int8.onnx",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def install_model() -> Path:
    if MODEL_PATH.is_file():
        return MODEL_DIR

    normalize_proxy_environment()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO_ID,
        local_dir=MODEL_DIR,
        allow_patterns=MODEL_FILES,
        max_workers=1,
    )
    missing = [path for path in MODEL_FILES if not (MODEL_DIR / path).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete Qwen3 model download: {missing}")
    return MODEL_DIR


class Qwen3OnnxEncoder:
    def __init__(self, model_dir: Path) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            padding_side="left",
            local_files_only=True,
        )
        options = ort.SessionOptions()
        # The quantized model itself uses about 2 GiB RSS. Keeping the batch and
        # thread counts deliberately small prevents the desktop from exhausting
        # RAM/swap while long articles are encoded.
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_int8.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool,
        batch_size: int = DEFAULT_BATCH_SIZE,
        checkpoint_path: Path | None = None,
    ) -> np.ndarray:
        if is_query:
            texts = [QUERY_INSTRUCTION + text for text in texts]

        fingerprint = _texts_fingerprint(texts, is_query=is_query)
        cached = _load_checkpoint(checkpoint_path, fingerprint, len(texts))
        batches: list[np.ndarray] = [cached] if cached is not None else []
        completed = len(cached) if cached is not None else 0
        if completed:
            print(
                f"resumed {completed}/{len(texts)} from {checkpoint_path}",
                flush=True,
            )

        for start in range(completed, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokenized = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="np",
            )
            inputs = {
                name: np.asarray(tokenized[name], dtype=np.int64)
                for name in self.input_names
                if name in tokenized
            }
            if "position_ids" in self.input_names and "position_ids" not in inputs:
                attention = np.asarray(tokenized["attention_mask"], dtype=np.int64)
                position_ids = np.maximum(attention.cumsum(axis=1) - 1, 0)
                inputs["position_ids"] = position_ids.astype(np.int64)

            batch_length = len(batch)
            for name in self.input_names:
                if name.startswith("past_key_values."):
                    inputs[name] = np.zeros(
                        (batch_length, 8, 0, 128), dtype=np.float32
                    )

            hidden = self.session.run(["last_hidden_state"], inputs)[0]
            embeddings = np.asarray(hidden[:, -1, :], dtype=np.float32)
            embeddings /= np.maximum(
                np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
            )
            batches.append(embeddings)
            done = min(start + batch_size, len(texts))
            print(f"encoded {done}/{len(texts)}", flush=True)
            if checkpoint_path is not None and (
                done == len(texts) or done % CHECKPOINT_EVERY == 0
            ):
                _save_checkpoint(
                    checkpoint_path,
                    np.vstack(batches),
                    fingerprint,
                )

        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(batches)


def _texts_fingerprint(texts: list[str], *, is_query: bool) -> str:
    digest = hashlib.sha256()
    digest.update(f"qwen3|query={is_query}|max_length={MAX_LENGTH}\n".encode())
    for text in texts:
        digest.update(text.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


def _load_checkpoint(
    path: Path | None,
    fingerprint: str,
    expected_count: int,
) -> np.ndarray | None:
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            stored_fingerprint = str(data["fingerprint"].item())
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    except (OSError, ValueError, KeyError):
        return None
    if stored_fingerprint != fingerprint or len(embeddings) > expected_count:
        return None
    return embeddings


def _save_checkpoint(
    path: Path,
    embeddings: np.ndarray,
    fingerprint: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("wb") as handle:
        np.savez(
            handle,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            fingerprint=np.asarray(fingerprint),
        )
    temporary_path.replace(path)


def article_scores(
    query_embeddings: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunk_article_ids: np.ndarray,
    article_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    similarities = query_embeddings @ chunk_embeddings.T
    scores = np.full(
        (len(query_embeddings), len(article_ids)), -1.0, dtype=np.float32
    )
    for article_position, article_id in enumerate(article_ids):
        mask = chunk_article_ids == article_id
        if mask.any():
            scores[:, article_position] = similarities[:, mask].max(axis=1)

    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    ranks[
        np.arange(len(query_embeddings))[:, None], order
    ] = np.arange(1, len(article_ids) + 1, dtype=np.int16)
    return scores, ranks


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


def main() -> None:
    model_dir = install_model()
    encoder = Qwen3OnnxEncoder(model_dir)
    chunks = pd.read_parquet(PROCESSED_DIR / "article_chunks.parquet")
    articles = pd.read_feather(DATA_DIR / "articles.f")
    calibration = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")

    article_ids = np.sort(articles["article_id"].astype(int).to_numpy())
    article_documents: list[str] = []
    for article_id in article_ids:
        rows = chunks[chunks["article_id"].astype(int) == int(article_id)]
        title = str(rows["article_title"].iloc[0]) if len(rows) else ""
        headings = "\n".join(
            heading
            for heading in dict.fromkeys(rows["section_title"].fillna("").astype(str))
            if heading and heading != title
        )
        body_preview = "\n".join(
            rows["embedding_text"].fillna("").astype(str)
        )[:4_000]
        article_documents.append(
            f"Название статьи: {title}\nРазделы:\n{headings}\n\n{body_preview}"
        )

    document_embeddings = encoder.encode(
        article_documents,
        is_query=False,
        checkpoint_path=PROCESSED_DIR / f"{MODEL_PREFIX}_articles.checkpoint.npz",
    )

    for split, queries in (("calibration", calibration), ("test", test)):
        query_embeddings = encoder.encode(
            queries["query_text"].fillna("").astype(str).tolist(),
            is_query=True,
            checkpoint_path=(
                PROCESSED_DIR / f"{MODEL_PREFIX}_{split}.checkpoint.npz"
            ),
        )
        scores, ranks = article_scores(
            query_embeddings,
            document_embeddings,
            article_ids,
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
