from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from scripts.build_qwen3_dense import _load_checkpoint, _save_checkpoint


MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 1
CHECKPOINT_EVERY = 8


def _fingerprint(texts: list[str], prefix: str, namespace: str) -> str:
    digest = hashlib.sha256(
        f"{namespace}|prefix={prefix}|max_length={MAX_LENGTH}\n".encode()
    )
    for text in texts:
        digest.update(text.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


class OnnxSentenceEncoder:
    def __init__(
        self,
        model_dir: Path,
        *,
        model_file: str,
        namespace: str,
    ) -> None:
        self.namespace = namespace
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_dir / model_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        output_names = [item.name for item in self.session.get_outputs()]
        self.output_name = (
            "sentence_embedding"
            if "sentence_embedding" in output_names
            else "last_hidden_state"
            if "last_hidden_state" in output_names
            else output_names[0]
        )

    def encode(
        self,
        texts: list[str],
        *,
        prefix: str,
        checkpoint_path: Path | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> np.ndarray:
        prefixed = [prefix + text for text in texts]
        fingerprint = _fingerprint(prefixed, prefix, self.namespace)
        cached = _load_checkpoint(checkpoint_path, fingerprint, len(prefixed))
        batches: list[np.ndarray] = [cached] if cached is not None else []
        completed = len(cached) if cached is not None else 0
        if completed:
            print(
                f"resumed {completed}/{len(prefixed)} from {checkpoint_path}",
                flush=True,
            )

        for start in range(completed, len(prefixed), batch_size):
            batch = prefixed[start : start + batch_size]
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
            output = np.asarray(
                self.session.run([self.output_name], inputs)[0],
                dtype=np.float32,
            )
            embeddings = output[:, 0, :] if output.ndim == 3 else output
            raw_norms = np.linalg.norm(
                embeddings.astype(np.float64), axis=1, keepdims=True
            )
            if not np.isfinite(raw_norms).all() or float(raw_norms.min()) < 1e-6:
                raise RuntimeError(
                    "ONNX encoder produced degenerate embeddings; this model "
                    "build is incompatible with the current CPU/runtime"
                )
            embeddings /= np.maximum(raw_norms.astype(np.float32), 1e-12)
            batches.append(embeddings)
            done = min(start + batch_size, len(prefixed))
            print(f"encoded {done}/{len(prefixed)}", flush=True)
            if checkpoint_path is not None and (
                done == len(prefixed) or done % CHECKPOINT_EVERY == 0
            ):
                _save_checkpoint(
                    checkpoint_path,
                    np.vstack(batches),
                    fingerprint,
                )

        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(batches)
