from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


# ----------------------------
# Filesystem helpers
# ----------------------------

def ensure_directory(path: os.PathLike | str) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


# ----------------------------
# Logging
# ----------------------------

def configure_logging(log_file: os.PathLike | str) -> logging.Logger:
    logger = logging.getLogger("hb_packager")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Avoid duplicate handlers if configure_logging is called again
    if logger.handlers:
        return logger

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def init_logger(out_dir: os.PathLike | str) -> logging.Logger:
    """Initialize a small logger writing to stdout and out/log.txt."""
    ensure_directory(out_dir)
    return configure_logging(Path(out_dir) / "log.txt")


# ----------------------------
# Generic helpers
# ----------------------------

def find_first_existing(paths: Iterable[os.PathLike | str] | None) -> Path | None:
    if not paths:
        return None
    for p in paths:
        p_path = Path(p)
        if p_path.exists():
            return p_path
    return None


def safe_str(value: object) -> str:
    try:
        return str(value).strip()
    except Exception:
        return ""


# ----------------------------
# Cost code extraction
# ----------------------------

COST_CODE_RE = re.compile(r"\b\d{2}-\d{2}-\d{3}\b")
EMBEDDED_COST_CODE_RE = re.compile(r"(?:\d{4}\.)?(\d{2}-\d{2}-\d{3})(?:\.[A-Z]{3})?")


def extract_cost_codes(text: str) -> List[str]:
    if not text:
        return []
    return COST_CODE_RE.findall(text)


def extract_embedded_cost_code(text: str) -> Optional[str]:
    if not text:
        return None
    m = EMBEDDED_COST_CODE_RE.search(text)
    return m.group(1) if m else None


# ----------------------------
# Month token detection
# ----------------------------

MONTH_ABBR = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

_MON_ALT = "|".join(MONTH_ABBR)
_RE_MON_YY = re.compile(fr"\b(?P<mon>{_MON_ALT})[-_/](?P<yy>\d{{2}})\b", re.IGNORECASE)
_RE_YY_MON = re.compile(fr"\b(?P<yy>\d{{2}})[-_/](?P<mon>{_MON_ALT})\b", re.IGNORECASE)
_RE_ACTUAL = re.compile(r"\bactual\b", re.IGNORECASE)


def detect_month_tokens(text: str) -> List[Dict[str, Any]]:
    """Detect tokens like 'Oct-24', '24-Oct', with optional 'Actual'.

    Returns list of dicts: {token, month, year2, is_actual}
    """
    results: List[Dict[str, Any]] = []
    if not text:
        return results

    def month_to_num(mon: str) -> int:
        try:
            return MONTH_ABBR.index(mon.title()) + 1
        except ValueError:
            return 0

    is_actual_anywhere = bool(_RE_ACTUAL.search(text))

    for m in _RE_MON_YY.finditer(text):
        token = m.group(0)
        month_num = month_to_num(m.group("mon"))
        yy = m.group("yy")
        results.append({
            "token": token,
            "month": month_num,
            "year2": yy,
            "is_actual": is_actual_anywhere or _is_token_actual(text, token),
        })

    for m in _RE_YY_MON.finditer(text):
        token = m.group(0)
        month_num = month_to_num(m.group("mon"))
        yy = m.group("yy")
        results.append({
            "token": token,
            "month": month_num,
            "year2": yy,
            "is_actual": is_actual_anywhere or _is_token_actual(text, token),
        })

    return results


def _is_token_actual(text: str, token: str) -> bool:
    # Check near the token for the word Actual
    idx = text.lower().find(token.lower())
    if idx == -1:
        return False
    window = text[max(0, idx - 10): idx + len(token) + 10]
    return bool(_RE_ACTUAL.search(window))


# ----------------------------
# Numbers
# ----------------------------

_RE_CLEAN = re.compile(r"[,$\s]")


def safe_number(value: Any) -> Optional[float]:
    """Coerce strings like "$1,234.56", "(2,345)", " -123 " to float, else None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except Exception:
            return None

    s = safe_str(value)
    if s == "":
        return None

    # Parentheses negative
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]

    # Remove currency, commas, spaces
    s = _RE_CLEAN.sub("", s)

    # Leading sign
    sign = -1.0 if negative or s.startswith("-") else 1.0
    if s.startswith(('+', '-')):
        s = s[1:]

    if s == "" or s.lower() in {"na", "n/a", "none", "null"}:
        return None

    try:
        return float(s) * sign
    except Exception:
        return None


def safe_numbers(values: Iterable[Any]) -> List[Optional[float]]:
    return [safe_number(v) for v in values]


# ----------------------------
# YAML / JSON
# ----------------------------

def _sanitize_pairs_to_dict(obj: Any) -> Any:
    """Convert list-of-pairs structures (from OrderedDict YAML tags) to dicts, recursively."""
    if isinstance(obj, list):
        if all(isinstance(it, (list, tuple)) and len(it) == 2 for it in obj):
            return {safe_str(k): _sanitize_pairs_to_dict(v) for k, v in obj}
        return [_sanitize_pairs_to_dict(it) for it in obj]
    if isinstance(obj, dict):
        return {safe_str(k): _sanitize_pairs_to_dict(v) for k, v in obj.items()}
    return obj


def load_yaml_safe(path: os.PathLike | str) -> Any:
    """Load YAML tolerating OrderedDict-like tags; return plain dict/list primitives."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    # Common legacy tags to neutralize
    text = text.replace("!!python/object/apply:collections.OrderedDict", "")
    text = text.replace("!!omap", "")

    class Loader(yaml.SafeLoader):
        pass

    # Support YAML omap explicitly (list of pairs)
    def construct_omap(loader: yaml.Loader, node: yaml.Node):
        omap = loader.construct_yaml_omap(node)  # type: ignore[attr-defined]
        return [(k, v) for k, v in omap]

    try:
        Loader.add_constructor("tag:yaml.org,2002:omap", construct_omap)  # type: ignore[arg-type]
    except Exception:
        # If not available on this PyYAML version, ignore
        pass

    data = yaml.load(text, Loader=Loader)
    return _sanitize_pairs_to_dict(data)


def load_json_safe(path: os.PathLike | str) -> Any:
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    # Unit-like demo for cost code extraction
    samples = [
        "Account 01-20-300 is valid",
        "Ref 2024.02-10-123.PDF",
        "No code here",
        "Extra 03-99-001 and 07-10-050 together",
    ]
    print("Cost code extraction demos:")
    for s in samples:
        print(f"- {s!r} -> {extract_cost_codes(s)} | embedded: {extract_embedded_cost_code(s)}")

    # Unit-like demo for number cleaning
    nums = [
        "$1,234.56",
        "(2,000)",
        " -3,210 ",
        "N/A",
        1050,
        None,
    ]
    print("\nNumber cleaning demos:")
    for n in nums:
        print(f"- {n!r} -> {safe_number(n)}")



