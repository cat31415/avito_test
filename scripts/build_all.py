from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from scripts.build_base_artifacts import require_private_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command_plan(
    *, device: str, batch_size: int | None, output: Path
) -> list[list[str]]:
    python = sys.executable
    frida = [
        python,
        "-m",
        "scripts.build_frida_official_dense",
        "--device",
        device,
    ]
    if batch_size is not None:
        frida.extend(["--batch-size", str(batch_size)])
    return [
        [python, "-m", "scripts.build_base_artifacts", "--device", device],
        [python, "-m", "scripts.build_extra_dense"],
        [python, "-m", "scripts.build_user_bge_dense"],
        frida,
        [python, "-m", "src.run_improved", "--out", str(output)],
        [python, "-m", "unittest", "discover", "-s", "tests", "-v"],
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild every derived artifact and answer.csv from supplied task data"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help=(
            "Embedding device. CPU is the reproducible default used for the "
            "approved answer hash; auto/cuda may differ at floating-point ties."
        ),
    )
    parser.add_argument("--frida-batch-size", type=int)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "answer.csv")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    require_private_inputs()
    plan = command_plan(
        device=args.device,
        batch_size=args.frida_batch_size,
        output=args.out.resolve(),
    )
    print("Full build plan:")
    for index, command in enumerate(plan, start=1):
        print(f"  {index}. {' '.join(command)}")
    if args.dry_run:
        return
    environment = os.environ.copy()
    if args.offline:
        environment["HF_HUB_OFFLINE"] = "1"
    for index, command in enumerate(plan, start=1):
        print(f"\n[{index}/{len(plan)}] {' '.join(command)}", flush=True)
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
