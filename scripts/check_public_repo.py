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
FORBIDDEN_NAMES = {".env", ".git-credentials"}
FORBIDDEN_SUFFIXES = (".f", ".key", ".p12", ".pem", ".pfx")


def tracked_files(project_root: Path = PROJECT_ROOT) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=project_root,
        check=True,
        capture_output=True,
    )
    return [value.decode("utf-8") for value in result.stdout.split(b"\0") if value]


def historical_files(project_root: Path = PROJECT_ROOT) -> list[str]:
    result = subprocess.run(
        ["git", "rev-list", "--objects", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        line.split(" ", maxsplit=1)[1]
        for line in result.stdout.splitlines()
        if " " in line
    ]


def is_forbidden_path(path: str) -> bool:
    value = Path(path)
    secret_environment = value.name == ".env" or (
        value.name.startswith(".env.") and value.name != ".env.example"
    )
    return (
        path in FORBIDDEN_PATHS
        or value.name in FORBIDDEN_NAMES
        or secret_environment
        or path.endswith(FORBIDDEN_SUFFIXES)
        or path.startswith(FORBIDDEN_PREFIXES)
    )


def notebook_has_private_output(path: Path) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return any(
        cell.get("outputs") or cell.get("execution_count") is not None
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def main() -> None:
    files = tracked_files()
    forbidden = [path for path in files if is_forbidden_path(path)]
    historical_forbidden = sorted(
        {path for path in historical_files() if is_forbidden_path(path)}
    )
    dirty_notebooks = [
        path
        for path in files
        if path.endswith(".ipynb") and notebook_has_private_output(PROJECT_ROOT / path)
    ]
    if forbidden or historical_forbidden or dirty_notebooks:
        details = []
        if forbidden:
            details.append("private/generated paths tracked: " + ", ".join(forbidden))
        if historical_forbidden:
            details.append(
                "private/generated paths present in HEAD history: "
                + ", ".join(historical_forbidden)
            )
        if dirty_notebooks:
            details.append(
                "notebooks contain outputs/execution state: "
                + ", ".join(dirty_notebooks)
            )
        raise SystemExit("Public repository check failed:\n- " + "\n- ".join(details))
    print(f"public repository check passed ({len(files)} tracked files)")


if __name__ == "__main__":
    main()
