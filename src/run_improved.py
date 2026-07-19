from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd

from .improved_ranker import ImprovedRanker, PROJECT_ROOT, validate_submission


APPROVED_ANSWER_SHA256 = (
    "676e45b33b28e80e3ce2ff931bae162259c24a75bbba7f91a49bbb75ddc3a42a"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_approved_answer(answer: pd.DataFrame, output: Path) -> str:
    """Write only the byte-identical approved submission, without clobbering it."""

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix=f".{output.stem}-",
            dir=output.parent,
            encoding="utf-8",
            newline="",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            answer.to_csv(temporary, index=False)
        digest = file_sha256(temporary_path)
        if digest != APPROVED_ANSWER_SHA256:
            raise RuntimeError(
                "Generated submission does not match the approved answer.csv: "
                f"expected {APPROVED_ANSWER_SHA256}, got {digest}. "
                "The existing output was left untouched."
            )
        if output.is_file() and file_sha256(output) == digest:
            temporary_path.unlink()
            temporary_path = None
            return digest
        os.replace(temporary_path, output)
        temporary_path = None
        return digest
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the improved ranker and write answer.csv"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="run strict grouped OOF evaluation"
    )
    parser.add_argument("--out", default=str(PROJECT_ROOT / "answer.csv"))
    args = parser.parse_args()

    ranker = ImprovedRanker()
    if args.evaluate:
        score, folds = ranker.evaluate()
        print(folds.to_string(index=False))
        print(f"grouped OOF MAP@10={score:.6f}")
        return

    answer = ranker.fit_predict()
    validate_submission(answer, ranker.test, ranker.article_ids)
    output = Path(args.out).resolve()
    digest = write_approved_answer(answer, output)
    print(f"wrote {output} ({len(answer)} rows, sha256={digest})")


if __name__ == "__main__":
    main()
