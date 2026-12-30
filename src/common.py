"""Paths, configuration, and identifier helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_config() -> dict:
    with (ROOT / "config.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def id_regex(config: dict) -> re.Pattern[str]:
    return re.compile(config["id_pattern"])


def extract_ids(text: str, pattern: re.Pattern[str]) -> list[str]:
    return pattern.findall(text or "")


def asserted_id(text: str, pattern: re.Pattern[str]) -> str | None:
    match = re.search(r"Technique ID:\s*(" + pattern.pattern + r")", text or "")
    return match.group(1) if match else None


def ensure_dirs() -> None:
    for name in ("data", "datasets", "results", "figures", "tables", "models/hf"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
