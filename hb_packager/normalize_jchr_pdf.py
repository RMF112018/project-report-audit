from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .utils import EMBEDDED_COST_CODE_RE, safe_number


TARGET_COLUMNS = [
    "division_or_code",
    "category",
    "budget",
    "cost_to_date",
    "current_cost",
    "previous_cost",
    "percent_of_budget",
]


JCHR_BASE_CATEGORIES = {
    "material": "Material",
    "labor": "Labor",
    "lab burden": "Lab Burden",
    "labor burden": "Lab Burden",
    "subcontracts": "Subcontracts",
    "subcontract": "Subcontracts",
    "subs": "Subcontracts",
    "total": "Total",
}


def _extract_lines_pdf(path: Path) -> List[str]:
    import pdfplumber

    lines: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text:
                lines.extend([ln.strip() for ln in text.splitlines() if ln.strip()])
    return lines


def _is_detail_line(ln: str) -> bool:
    # Heuristics: many detail lines have Vendor, Invoice, SRC, Date, etc.
    l = ln.lower()
    detail_tokens = ["vendor", "invoice", "src", "date", "job", "check", "po", "description"]
    return any(tok in l for tok in detail_tokens)


def _parse_numeric_tail(tokens: List[str]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Return (budget, cost_to_date, current_cost, previous_cost) from rightmost tokens if present."""
    nums: List[Optional[float]] = []
    for t in reversed(tokens):
        nums.append(safe_number(t))
        if len(nums) >= 4:
            break
    nums = [n for n in nums if n is not None]
    while len(nums) < 4:
        nums.append(None)
    # We collected from right; reverse into left-to-right order
    budget, ctd, curr, prev = (None, None, None, None)
    if nums:
        budget = nums[-1]
    if len(nums) > 1:
        ctd = nums[-2]
    if len(nums) > 2:
        curr = nums[-3]
    if len(nums) > 3:
        prev = nums[-4]
    return budget, ctd, curr, prev


def _percent_at_end(tokens: List[str]) -> Optional[float]:
    if not tokens:
        return None
    tail = tokens[-1].strip()
    if tail.endswith("%"):
        return safe_number(tail.strip("%"))
    return None


def normalize_jchr_pdf(path: str, knowledge: Dict[str, Any] | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    p = Path(path)
    warnings: List[str] = []

    try:
        lines = _extract_lines_pdf(p)
    except Exception as exc:
        warnings.append(f"text extraction failed: {exc}")
        lines = []

    rows: List[Dict[str, Any]] = []
    current_division_or_code: Optional[str] = None

    for ln in lines:
        # Identify divisions or cost codes
        code_match = EMBEDDED_COST_CODE_RE.search(ln)
        if code_match:
            current_division_or_code = code_match.group(1)

        # Skip pure detail lines unless numeric amounts are present
        tokens = ln.split()
        if _is_detail_line(ln) and not any(safe_number(t) is not None for t in tokens):
            continue

        # Category detection
        category: Optional[str] = None
        low = ln.lower()
        for key, human in JCHR_BASE_CATEGORIES.items():
            if key in low:
                category = human
                break

        # Extract numeric tail values
        budget, ctd, curr, prev = _parse_numeric_tail(tokens)
        pct = _percent_at_end(tokens)

        if any(v is not None for v in (budget, ctd, curr, prev, pct)):
            rows.append({
                "division_or_code": current_division_or_code,
                "category": category,
                "budget": budget,
                "cost_to_date": ctd,
                "current_cost": curr,
                "previous_cost": prev,
                "percent_of_budget": pct,
            })

    df = pd.DataFrame(rows, columns=TARGET_COLUMNS)

    # Optional mapping of labels if knowledge synonyms provided (not much to map here but included for parity)
    if knowledge and isinstance(knowledge, dict):
        syn = (knowledge.get("synonyms") or {}).get("jchr") or {}
        # If synonym instructions include category renames, apply
        if isinstance(syn, dict) and "category" in syn:
            cat_map = syn.get("category")
            if isinstance(cat_map, dict) and not df.empty:
                df["category"] = df["category"].map(lambda x: cat_map.get(str(x), x))

    report = {
        "row_count": int(len(df)),
        "warnings": warnings,
    }
    return df, report


