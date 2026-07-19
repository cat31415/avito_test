from __future__ import annotations

import argparse
import os
from collections.abc import MutableMapping
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

from huggingface_hub import snapshot_download


DENSE_MODEL_REPO_ID = "intfloat/multilingual-e5-base"
DENSE_MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
DENSE_MODEL_DIR = Path("models") / "multilingual-e5-base"

DENSE_MODEL_ALLOW_PATTERNS = [
    "1_Pooling/config.json",
    "config.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

DENSE_MODEL_REQUIRED_FILES = [
    "1_Pooling/config.json",
    "config.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

PROXY_ENV_PAIRS = [
    ("http_proxy", "HTTP_PROXY"),
    ("https_proxy", "HTTPS_PROXY"),
]


class ModelInstallError(RuntimeError):
    pass


def _is_valid_proxy_url(value: str | None) -> bool:
    if not value:
        return False

    parsed = urlsplit(value)
    try:
        parsed.port
    except ValueError:
        return False

    return parsed.scheme in {"http", "https", "socks5", "socks5h"} and bool(
        parsed.hostname
    )


def _masked_proxy(value: str) -> str:
    parsed = urlsplit(value)
    host = parsed.hostname or "<missing-host>"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}"


def normalize_proxy_environment(
    env: MutableMapping[str, str] = os.environ,
) -> list[str]:
    notes: list[str] = []

    for lower_name, upper_name in PROXY_ENV_PAIRS:
        lower_value = env.get(lower_name)
        upper_value = env.get(upper_name)
        lower_valid = _is_valid_proxy_url(lower_value)
        upper_valid = _is_valid_proxy_url(upper_value)

        if lower_value and not lower_valid:
            if upper_value and upper_valid:
                env[lower_name] = upper_value
                notes.append(
                    f"{lower_name} repaired from {upper_name} "
                    f"({_masked_proxy(upper_value)})"
                )
            else:
                env.pop(lower_name, None)
                notes.append(f"{lower_name} removed because it is malformed")

        if upper_value and not upper_valid:
            if lower_value and lower_valid:
                env[upper_name] = lower_value
                notes.append(
                    f"{upper_name} repaired from {lower_name} "
                    f"({_masked_proxy(lower_value)})"
                )
            else:
                env.pop(upper_name, None)
                notes.append(f"{upper_name} removed because it is malformed")

    return notes


def missing_dense_model_files(model_dir: Path) -> list[str]:
    return [
        relative_path
        for relative_path in DENSE_MODEL_REQUIRED_FILES
        if not (model_dir / relative_path).is_file()
    ]


def dense_model_is_installed(model_dir: Path) -> bool:
    return not missing_dense_model_files(model_dir)


def project_root_from(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser().resolve()

    return Path(__file__).resolve().parents[1]


def install_dense_model(
    *,
    project_root: Path | str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> Path:
    root = project_root_from(project_root)
    model_dir = root / DENSE_MODEL_DIR

    if model_dir.exists() and not model_dir.is_dir():
        raise ModelInstallError(f"Model path is not a directory: {model_dir}")

    if not force_download and dense_model_is_installed(model_dir):
        return model_dir

    normalize_proxy_environment()
    model_dir.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=DENSE_MODEL_REPO_ID,
            revision=DENSE_MODEL_REVISION,
            local_dir=model_dir,
            allow_patterns=DENSE_MODEL_ALLOW_PATTERNS,
            max_workers=1,
            force_download=force_download,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        missing = missing_dense_model_files(model_dir)
        missing_text = ", ".join(missing) if missing else "none"
        raise ModelInstallError(
            "Failed to install dense model "
            f"{DENSE_MODEL_REPO_ID} into {model_dir}. "
            f"Missing files after the attempt: {missing_text}. "
            "Check network/proxy settings or rerun with cached files present."
        ) from exc

    missing = missing_dense_model_files(model_dir)
    if missing:
        raise ModelInstallError(
            f"Model download finished, but {model_dir} is incomplete. "
            f"Missing files: {', '.join(missing)}"
        )

    return model_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install the local dense retrieval model."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root. Defaults to the parent of this script directory.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload files even if the model already exists.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not contact Hugging Face; only validate/use local cache.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only validate that the local model directory is complete.",
    )
    args = parser.parse_args(argv)

    model_dir = project_root_from(args.project_root) / DENSE_MODEL_DIR
    if args.check:
        missing = missing_dense_model_files(model_dir)
        if missing:
            print(f"Model is incomplete: {model_dir}")
            print("Missing files:")
            for relative_path in missing:
                print(f"- {relative_path}")
            return 1

        print(f"Model is installed: {model_dir}")
        return 0

    for note in normalize_proxy_environment():
        print(f"Proxy environment: {note}")

    installed_path = install_dense_model(
        project_root=args.project_root,
        force_download=args.force_download,
        local_files_only=args.local_files_only,
    )
    print(f"Model installed: {installed_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
