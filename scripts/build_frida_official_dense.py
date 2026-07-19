from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "1800")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from scripts.build_qwen3_dense import (
    _load_checkpoint,
    _save_checkpoint,
    article_scores,
)
from scripts.install_models import normalize_proxy_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_REPO_ID = "ai-forever/FRIDA"
MODEL_REVISION = "aed004da8d09c33f6a51240fd9f5bcc625225b67"
MODEL_DIR = PROJECT_ROOT / "models" / "frida-official"
MODEL_PATH = MODEL_DIR / "model.safetensors"
MODEL_PREFIX = "frida_official"
MAX_LENGTH = 512
CHUNK_WORDS = 90
CHUNK_OVERLAP = 20
CPU_BATCH_SIZE = 1
CUDA_BATCH_SIZE = 16
PROGRESS_EVERY = 8
CHECKPOINT_EVERY = 128
MIN_CPU_AVAILABLE_GIB = 6.0
MODEL_FILES = [
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "merges.txt",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def available_memory_gib() -> float:
    values: dict[str, int] = {}
    with Path("/proc/meminfo").open() as handle:
        for line in handle:
            name, raw_value = line.split(":", maxsplit=1)
            values[name] = int(raw_value.strip().split()[0])
    return values.get("MemAvailable", 0) / 1024**2


def ensure_safe_cpu_memory() -> None:
    available = available_memory_gib()
    if available < MIN_CPU_AVAILABLE_GIB:
        raise RuntimeError(
            f"FRIDA needs at least {MIN_CPU_AVAILABLE_GIB:.1f} GiB available "
            f"RAM for a safe CPU load; only {available:.1f} GiB is available"
        )


def frida_document_chunks(chunks: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    article_ids: list[int] = []
    texts: list[str] = []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    if step < 1:
        raise ValueError("FRIDA chunk overlap must be smaller than chunk size")

    for row in chunks.itertuples(index=False):
        raw_text = str(row.embedding_text or "").strip()
        if "\n\n" in raw_text:
            metadata, body = raw_text.split("\n\n", maxsplit=1)
        else:
            metadata, body = "", raw_text
        words = body.split()
        if not words:
            words = raw_text.split()
            metadata = ""
        for start in range(0, len(words), step):
            body_piece = " ".join(words[start : start + CHUNK_WORDS])
            text = f"{metadata}\n\n{body_piece}".strip()
            if text:
                article_ids.append(int(row.article_id))
                texts.append(text)
            if start + CHUNK_WORDS >= len(words):
                break
    return np.asarray(article_ids, dtype=np.int64), texts


def deduplicate_texts(texts: list[str]) -> tuple[list[str], np.ndarray]:
    unique_texts: list[str] = []
    text_positions: dict[str, int] = {}
    inverse = np.empty(len(texts), dtype=np.int32)
    for position, value in enumerate(texts):
        unique_position = text_positions.get(value)
        if unique_position is None:
            unique_position = len(unique_texts)
            text_positions[value] = unique_position
            unique_texts.append(value)
        inverse[position] = unique_position
    return unique_texts, inverse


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
        raise RuntimeError(f"Incomplete FRIDA download: {missing}")
    return MODEL_DIR


def texts_fingerprint(texts: list[str], prompt_name: str) -> str:
    digest = hashlib.sha256(
        f"{MODEL_PREFIX}|prompt={prompt_name}|max_length={MAX_LENGTH}\n".encode()
    )
    for value in texts:
        digest.update(value.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


def encode_checkpointed(
    model: SentenceTransformer,
    texts: list[str],
    *,
    prompt_name: str,
    checkpoint_path: Path,
    batch_size: int,
) -> np.ndarray:
    fingerprint = texts_fingerprint(texts, prompt_name)
    cached = _load_checkpoint(checkpoint_path, fingerprint, len(texts))
    batches: list[np.ndarray] = [cached] if cached is not None else []
    completed = len(cached) if cached is not None else 0
    if completed:
        print(
            f"resumed {prompt_name} {completed}/{len(texts)} from {checkpoint_path}",
            flush=True,
        )

    for start in range(completed, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        embeddings = np.asarray(
            model.encode(
                batch,
                prompt_name=prompt_name,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
        if not np.isfinite(embeddings).all() or float(norms.min()) < 0.99:
            raise RuntimeError("FRIDA produced invalid or non-normalized embeddings")
        batches.append(embeddings)
        done = min(start + batch_size, len(texts))
        if done == len(texts) or done % PROGRESS_EVERY == 0:
            print(f"encoded {prompt_name} {done}/{len(texts)}", flush=True)
        if done == len(texts) or done % CHECKPOINT_EVERY == 0:
            _save_checkpoint(checkpoint_path, np.vstack(batches), fingerprint)

    if not batches:
        return np.empty((0, 0), dtype=np.float32)
    return np.vstack(batches)


def encode_length_sorted(
    model: SentenceTransformer,
    texts: list[str],
    *,
    prompt_name: str,
    checkpoint_path: Path,
    batch_size: int,
) -> np.ndarray:
    order = np.argsort(np.fromiter(map(len, texts), dtype=np.int32), kind="stable")
    sorted_texts = [texts[int(position)] for position in order]
    sorted_embeddings = encode_checkpointed(
        model,
        sorted_texts,
        prompt_name=prompt_name,
        checkpoint_path=checkpoint_path,
        batch_size=batch_size,
    )
    embeddings = np.empty_like(sorted_embeddings)
    embeddings[order] = sorted_embeddings
    return embeddings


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build official FRIDA chunk-level article scores safely"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--batch-size", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    )
    device = "cuda" if use_cuda else "cpu"
    if device == "cpu":
        ensure_safe_cpu_memory()
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.set_num_interop_threads(1)
    batch_size = args.batch_size or (
        CUDA_BATCH_SIZE if device == "cuda" else CPU_BATCH_SIZE
    )
    if batch_size < 1:
        raise ValueError("batch size must be positive")

    model_dir = install_model()
    print(f"loading FRIDA on {device} with batch_size={batch_size}", flush=True)
    model = SentenceTransformer(
        str(model_dir),
        device=device,
        local_files_only=True,
        model_kwargs={"low_cpu_mem_usage": True},
    )
    model.max_seq_length = MAX_LENGTH

    chunks = pd.read_parquet(PROCESSED_DIR / "article_chunks.parquet")
    calibration = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")
    chunk_article_ids, chunk_texts = frida_document_chunks(chunks)
    unique_chunk_texts, chunk_text_inverse = deduplicate_texts(chunk_texts)
    article_ids = np.sort(np.unique(chunk_article_ids))
    print(
        f"prepared {len(chunk_texts)} FRIDA chunks ({len(unique_chunk_texts)} unique) "
        f"from {len(chunks)} source chunks",
        flush=True,
    )

    unique_chunk_embeddings = encode_length_sorted(
        model,
        unique_chunk_texts,
        prompt_name="search_document",
        checkpoint_path=(PROCESSED_DIR / f"{MODEL_PREFIX}_chunks.checkpoint.npz"),
        batch_size=batch_size,
    )
    chunk_embeddings = unique_chunk_embeddings[chunk_text_inverse]
    for split, queries in (("calibration", calibration), ("test", test)):
        query_embeddings = encode_length_sorted(
            model,
            queries["query_text"].fillna("").astype(str).tolist(),
            prompt_name="search_query",
            checkpoint_path=(PROCESSED_DIR / f"{MODEL_PREFIX}_{split}.checkpoint.npz"),
            batch_size=batch_size,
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
