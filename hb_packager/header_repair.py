from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from .utils import COST_CODE_RE, EMBEDDED_COST_CODE_RE, safe_str


DEFAULT_SYNONYMS: Dict[str, str] = {
    # cost code
    "costcode": "cost_code",
    "cost code": "cost_code",
    "code": "cost_code",
    "cc": "cost_code",
    "account": "cost_code",
    # description
    "desc": "description",
    "cost description": "description",
    "name": "description",
    # amounts
    "amount": "amount",
    "total": "amount",
    "budget": "amount",
    "forecast": "amount",
    "value": "amount",
}


def canonicalize_column_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split())


def apply_header_synonyms(df: pd.DataFrame, synonyms: Dict[str, str] | None = None) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    mapping = dict(DEFAULT_SYNONYMS)
    if synonyms:
        # Normalize keys of incoming synonyms
        mapping.update({canonicalize_column_name(k): v for k, v in synonyms.items()})

    rename_map: Dict[str, str] = {}
    for col in df.columns:
        key = canonicalize_column_name(str(col))
        rename_map[col] = mapping.get(key, key.replace(" ", "_"))

    df = df.rename(columns=rename_map)
    return df


# ---------------------------------------------------------------------------
# Header promotion and cost code helpers
# ---------------------------------------------------------------------------

_HEADER_TOKENS = {
    "cost",
    "code",
    "cost code",
    "desc",
    "description",
    "budget",
    "actual",
    "forecast",
    "eac",
    "variance",
    "pending",
    "open",
    "pcco",
    # months
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
}


def _row_header_score(values: Sequence[object]) -> int:
    text = " ".join([safe_str(v).lower() for v in values if safe_str(v)])
    if not text:
        return 0
    score = 0
    for tok in _HEADER_TOKENS:
        if tok in text:
            score += 1
    return score


def promote_header(df: pd.DataFrame, max_rows: int = 20) -> Tuple[pd.DataFrame, int]:
    """Search first N rows to find header row, optionally combine top 2 rows.

    - Scores rows by number of header-like tokens present
    - Picks best row; if a second-best exists with score >= 50% of best, combine
    - Collapses whitespace; blanks replaced with "col_{i}"
    - Returns (new_df, header_row_index_used)
    """
    if df is None or df.empty:
        return df, -1

    n = min(max_rows, len(df))
    scores: List[Tuple[int, int]] = []  # (score, row_index)
    for i in range(n):
        scores.append((_row_header_score(df.iloc[i].tolist()), i))
    scores.sort(key=lambda x: (-x[0], x[1]))

    best_score, best_idx = scores[0]
    if best_score <= 0:
        # No useful header row found; return unchanged with -1
        return df, -1

    second_idx: Optional[int] = None
    if len(scores) > 1 and scores[1][0] >= max(1, best_score // 2):
        second_idx = scores[1][1]

    header_parts: List[List[str]] = []
    row_best = df.iloc[best_idx].tolist()
    row_second = df.iloc[second_idx].tolist() if second_idx is not None else None
    for col_i in range(len(df.columns)):
        parts: List[str] = []
        a = safe_str(row_best[col_i]) if col_i < len(row_best) else ""
        b = safe_str(row_second[col_i]) if row_second is not None and col_i < len(row_second) else ""
        if a:
            parts.append(a)
        if b and b.lower() not in a.lower():
            parts.append(b)
        header_parts.append(parts)

    new_cols: List[str] = []
    for i, parts in enumerate(header_parts):
        combined = " ".join(" ".join(parts).split())
        name = combined if combined else f"col_{i}"
        # normalize: lower and replace spaces with underscore
        name = "_".join(name.strip().lower().split())
        new_cols.append(name)

    df2 = df.copy()
    df2.columns = new_cols
    # Drop used header rows and reset index
    drop_rows = [best_idx] + ([second_idx] if second_idx is not None else [])
    df2 = df2.drop(index=drop_rows).reset_index(drop=True)
    return df2, int(best_idx)


def extract_clean_cost_code(value: object) -> Optional[str]:
    s = safe_str(value)
    if not s:
        return None
    m = EMBEDDED_COST_CODE_RE.search(s)
    if m:
        return m.group(1)
    m2 = COST_CODE_RE.search(s)
    if m2:
        return m2.group(0)
    return None


def find_cost_code_col(df: pd.DataFrame) -> Optional[str]:
    if df is None or df.empty:
        return None
    best_col: Optional[str] = None
    best_hits = -1
    for col in df.columns:
        series = df[col]
        hits = 0
        for v in series:
            if extract_clean_cost_code(v):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_col = str(col)
    return best_col


# Example demo (not executed):
#
# import pandas as pd
# raw = pd.DataFrame([
#     ["Cost", "Code", "Description", "Forecast"],
#     ["01", "20-300", "General Conditions", "1,000"],
#     ["02", "00-200", "Sitework", "2,000"],
# ])
# raw.columns = ["A", "B", "C", "D"]  # bad headers
# repaired, used_row = promote_header(raw, max_rows=2)
# # repaired.columns -> ['cost', 'code', 'description', 'forecast']
# # find_cost_code_col(repaired) -> likely 'code'
# # extract_clean_cost_code('Ref 2024.01-20-300.PDF') -> '01-20-300'



