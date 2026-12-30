"""Run the study in order: build, encode, retrieve, generate, NLI, report."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_attack import build
from report import main as report
from run_study import encode_stage, generate_stage, nli_stage, retrieve_stage


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in {"build", "all"}:
        print(build())
    if stage in {"encode", "all"}:
        encode_stage()
    if stage in {"retrieve", "all"}:
        retrieve_stage()
    if stage in {"generate", "all"}:
        generate_stage()
    if stage in {"nli", "all"}:
        nli_stage()
    if stage in {"report", "all"}:
        report()


if __name__ == "__main__":
    main()
