from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List


FILE_CLASSES = {
    "forecast": ("forecast",),
    "budget_pdf": ("budget",),
    "jchr_pdf": ("jchr", "job cost history", "cost history"),
    "xer": ("xer", "schedule"),
}

FORECAST_EXTS = {".csv", ".xlsx", ".xls"}
BUDGET_EXTS = {".pdf"}
JCHR_EXTS = {".pdf"}
XER_EXTS = {".xer"}


def _matches_any(name: str, needles: tuple[str, ...]) -> bool:
    n_lower = name.lower()
    return any(needle in n_lower for needle in needles)


def discover_inputs(input_dir: os.PathLike | str) -> Dict[str, List[str]]:
    root = Path(input_dir)
    discovered: Dict[str, List[str]] = {"forecast": [], "budget_pdf": [], "jchr_pdf": [], "xer": [], "others": []}
    if not root.exists():
        return discovered

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        suffix = path.suffix.lower()

        if suffix in FORECAST_EXTS and _matches_any(name, FILE_CLASSES["forecast"]):
            discovered["forecast"].append(str(path))
        elif suffix in BUDGET_EXTS and _matches_any(name, FILE_CLASSES["budget_pdf"]):
            discovered["budget_pdf"].append(str(path))
        elif suffix in JCHR_EXTS and _matches_any(name, FILE_CLASSES["jchr_pdf"]):
            discovered["jchr_pdf"].append(str(path))
        elif suffix in XER_EXTS:
            discovered["xer"].append(str(path))
        else:
            discovered["others"].append(str(path))

    return discovered


