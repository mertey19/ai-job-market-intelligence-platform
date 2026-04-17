from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_directories(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def to_snake_case(value: str) -> str:
    cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
    return "".join(ch for ch in cleaned if ch.isalnum() or ch == "_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: to_snake_case(col) for col in df.columns}
    return df.rename(columns=renamed)


def parse_skill_list(skills_value: Any) -> list[str]:
    if pd.isna(skills_value):
        return []
    if isinstance(skills_value, list):
        raw_items = skills_value
    else:
        text = str(skills_value).replace("|", ",").replace("/", ",")
        raw_items = text.split(",")
    parsed = [item.strip().lower() for item in raw_items if str(item).strip()]
    return sorted(set(parsed))


def safe_json_dump(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def set_global_random_seed(seed: int) -> None:
    np.random.seed(seed)
