from __future__ import annotations

import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PREFIXES = ("data/processed/", "models/", "outputs/")
FORBIDDEN_PATHS = {
    "answer.csv",
    "data/articles.f",
    "data/calibration.f",
    "data/test.f",
}


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    return [
        value.decode("utf-8")
        for value in result.stdout.split(b"\0")
        if value
    ]


def notebook_has_private_output(path: Path) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return any(
        cell.get("outputs") or cell.get("execution_count") is not None
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def main() -> None:
    files = tracked_files()
    forbidden = [
        path
        for path in files
        if path in FORBIDDEN_PATHS
        or path.endswith(".f")
        or path.startswith(FORBIDDEN_PREFIXES)
    ]
    dirty_notebooks = [
        path
        for path in files
        if path.endswith(".ipynb")
        and notebook_has_private_output(PROJECT_ROOT / path)
    ]
    if forbidden or dirty_notebooks:
        details = []
        if forbidden:
            details.append("private/generated paths tracked: " + ", ".join(forbidden))
        if dirty_notebooks:
            details.append(
                "notebooks contain outputs/execution state: "
                + ", ".join(dirty_notebooks)
            )
        raise SystemExit("Public repository check failed:\n- " + "\n- ".join(details))
    print(f"public repository check passed ({len(files)} tracked files)")


if __name__ == "__main__":
    main()
