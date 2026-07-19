from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def sanitize_notebook(path: Path, *, check: bool = False) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    metadata = notebook.setdefault("metadata", {})
    if "widgets" in metadata:
        changed = True
        if not check:
            metadata.pop("widgets", None)
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("execution_count") is not None or cell.get("outputs"):
            changed = True
        if not check:
            cell["execution_count"] = None
            cell["outputs"] = []
    if changed and not check:
        path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove notebook execution state that can expose private task data"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or sorted(NOTEBOOK_DIR.glob("*.ipynb"))
    changed = [path for path in paths if sanitize_notebook(path, check=args.check)]
    if args.check and changed:
        raise SystemExit(
            "Notebook outputs/execution state must be removed: "
            + ", ".join(map(str, changed))
        )
    if args.check:
        print(f"notebook privacy check passed ({len(paths)} notebooks)")
    else:
        print(f"sanitized {len(changed)} of {len(paths)} notebooks")


if __name__ == "__main__":
    main()
