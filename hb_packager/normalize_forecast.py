from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import chardet
import pandas as pd

from .header_repair import (
    apply_header_synonyms,
    extract_clean_cost_code,
    find_cost_code_col,
    promote_header,
)
from .synonyms import normalize_header
from .utils import detect_month_tokens, safe_number


FORECAST_BASE_SYNONYMS: Dict[str, str] = {
    # identifiers
    "costcode": "cost_code",
    "cost code": "cost_code",
    "code": "cost_code",
    "account": "cost_code",
    "cc": "cost_code",
    "description": "description",
    "desc": "description",
    # budgets and financials
    "original budget": "original_budget",
    "orig budget": "original_budget",
    "original": "original_budget",
    "approved cos": "approved_cos",
    "approved co": "approved_cos",
    "approved change orders": "approved_cos",
    "approved changes": "approved_cos",
    "revised budget": "revised_budget",
    "current budget": "revised_budget",
    "current": "revised_budget",
    "committed to date": "committed_to_date",
    "committed": "committed_to_date",
    "commitments to date": "committed_to_date",
    "actuals to date": "actuals_to_date",
    "actuals": "actuals_to_date",
    "actual cost": "actuals_to_date",
    "open commitments": "open_commitments",
    "open commit": "open_commitments",
    "pending co": "pending_co",
    "pending cos": "pending_co",
    "pending change orders": "pending_co",
    "forecast eac": "forecast_eac",
    "eac": "forecast_eac",
    "forecast": "forecast_eac",
    "variance to budget": "variance_to_budget",
    "var to budget": "variance_to_budget",
    "variance budget": "variance_to_budget",
    "variance to commit": "variance_to_commit",
    "var to commit": "variance_to_commit",
}


def _read_csv_with_encoding(path: Path) -> pd.DataFrame:
    with open(path, "rb") as f:
        raw = f.read(200_000)
    enc = chardet.detect(raw).get("encoding") or "utf-8"
    try:
        return pd.read_csv(path, encoding=enc)
    except Exception:
        return pd.read_csv(path, encoding="utf-8", errors="replace")


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return _read_csv_with_encoding(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported forecast file type: {path}")


def _year2_to_year4(yy: str) -> int:
    try:
        n = int(yy)
        return 2000 + n
    except Exception:
        return 2000


def _rename_with_knowledge(columns: Iterable[str], knowledge: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Return (rename_map, header_report)

    header_report maps original -> {canonical, score, source}
    """
    syn_block = {}
    if knowledge and isinstance(knowledge, dict):
        syn_block = (knowledge.get("synonyms") or {}).get("forecast", {})

    # Merge base synonyms if provided block is flat mapping
    merged_block: Dict[str, str] = dict(FORECAST_BASE_SYNONYMS)
    if isinstance(syn_block, dict):
        for k, v in syn_block.items():
            if isinstance(v, str):
                merged_block[str(k)] = v

    rename: Dict[str, str] = {}
    report: Dict[str, Dict[str, Any]] = {}
    for col in columns:
        label = str(col)
        # month detection
        months = detect_month_tokens(label)
        if months:
            m = months[0]
            yyyy_mm = f"{_year2_to_year4(m['year2']):04d}-{int(m['month']):02d}"
            canon = f"period_{'actual' if m['is_actual'] else 'plan'}:{yyyy_mm}"
            rename[label] = canon
            report[label] = {"canonical": canon, "score": 100, "source": "month"}
            continue

        # header normalization using synonyms and fuzzy
        canon, score, source = normalize_header(label, merged_block, fuzzy_threshold=85)
        rename[label] = canon.replace(" ", "_")
        report[label] = {"canonical": rename[label], "score": score, "source": source}

    return rename, report


def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """If multiple columns share the same name, coalesce row-wise first non-null into a single column.

    Keeps the first occurrence's position and drops the rest.
    """
    if df is None or df.empty:
        return df
    cols = list(df.columns)
    seen = set()
    for name in list(df.columns):
        if name in seen:
            continue
        seen.add(name)
        mask = [c == name for c in df.columns]
        if sum(mask) <= 1:
            continue
        block = df.loc[:, mask]
        merged = block.bfill(axis=1).iloc[:, 0]
        # Drop all occurrences of this name
        df = df.loc[:, ~pd.Index(df.columns).isin([name])]
        # Re-insert a single merged column at the end with same name
        df[name] = merged
    return df


def normalize_forecast(path: str, knowledge: Dict[str, Any] | None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    p = Path(path)
    df = _read_any(p)
    if df is None or df.empty:
        empty = pd.DataFrame(columns=["cost_code", "description"]).copy()
        return empty, {"header_map": {}, "coverage_percent": 0.0, "sample_codes": []}

    # Promote headers and drop header rows
    df2, used_row = promote_header(df, max_rows=20)

    # Find cost code column and extract
    cost_col = find_cost_code_col(df2)
    cost_code = None
    if cost_col:
        # Guard against cost_col being a duplicated label resulting in a DataFrame slice
        col_obj = df2[cost_col]
        if isinstance(col_obj, pd.DataFrame):
            series = col_obj.bfill(axis=1).iloc[:, 0]
        else:
            series = col_obj
        cost_code = series.map(extract_clean_cost_code)

    # Build rename map
    rename_map, header_meta = _rename_with_knowledge(df2.columns, knowledge or {})
    df3 = df2.rename(columns=rename_map)
    # Coalesce duplicate columns created by header mapping
    df3 = _coalesce_duplicate_columns(df3)

    # If there is no cost_code column yet, try to use the detected one
    if "cost_code" not in df3.columns and cost_col:
        df3["cost_code"] = cost_code

    # Construct output columns
    base_cols = [
        "cost_code",
        "description",
        "original_budget",
        "approved_cos",
        "revised_budget",
        "committed_to_date",
        "actuals_to_date",
        "open_commitments",
        "pending_co",
        "forecast_eac",
        "variance_to_budget",
        "variance_to_commit",
    ]

    # Identify dynamic period columns
    period_cols = sorted([c for c in df3.columns if c.startswith("period_plan:") or c.startswith("period_actual:")])

    # Reduce to relevant columns; keep existing subset
    keep_cols = [c for c in base_cols if c in df3.columns] + period_cols
    out = df3[keep_cols].copy() if keep_cols else pd.DataFrame(columns=["cost_code", "description"]).copy()

    # Ensure essential columns exist
    if "cost_code" not in out.columns and cost_code is not None:
        out["cost_code"] = cost_code
    if "description" not in out.columns:
        out["description"] = pd.NA

    # Convert numerics for known numeric fields
    numeric_cols = [c for c in out.columns if c not in ("cost_code", "description")]
    for c in numeric_cols:
        out[c] = [safe_number(v) for v in out[c]]

    # Drop rows without cost_code
    total_rows = len(out)
    if "cost_code" in out.columns:
        out = out.dropna(subset=["cost_code"]).reset_index(drop=True)
        non_null = out["cost_code"].notna().sum()
        coverage = float(non_null) / float(total_rows) if total_rows else 0.0
        sample_codes = list(out["cost_code"].dropna().astype(str).head(5))
    else:
        coverage = 0.0
        sample_codes = []

    report = {
        "header_map": header_meta,
        "coverage_percent": round(coverage * 100.0, 2),
        "sample_codes": sample_codes,
    }
    return out, report


# Backward-compatible helper used by CLI earlier
def _choose_amount_column(columns: List[str]) -> Optional[str]:
    preferred = [
        "amount",
        "forecast",
        "budget",
        "value",
        "total",
    ]
    lower_cols = [c.lower() for c in columns]
    for key in preferred:
        if key in lower_cols:
            return columns[lower_cols.index(key)]
    for col in reversed(columns):
        lc = col.lower()
        if any(k in lc for k in ("amount", "forecast", "budget", "total", "value")):
            return col
    return None


def normalize_forecast_file(path: str, header_synonyms: Dict[str, str] | None = None) -> pd.DataFrame:
    # Minimal legacy behavior: return cost_code + amount + description if possible
    p = Path(path)
    df = _read_any(p)
    if df is None or df.empty:
        return pd.DataFrame(columns=["cost_code", "amount", "description"])  # empty normalized

    df, _ = promote_header(df, max_rows=20)
    cost_col = find_cost_code_col(df)
    if cost_col:
        df["cost_code"] = df[cost_col].map(extract_clean_cost_code)
    df = apply_header_synonyms(df, header_synonyms)

    if "cost_code" not in df.columns:
        return pd.DataFrame(columns=["cost_code", "amount", "description"])  # empty normalized

    amt_col = _choose_amount_column(list(df.columns))
    if amt_col is None:
        df["amount"] = pd.NA
    else:
        df["amount"] = pd.to_numeric(df[amt_col], errors="coerce")
    desc_col = "description" if "description" in df.columns else None
    cols = ["cost_code", "amount"] + ([desc_col] if desc_col else [])
    out = df[cols].copy()
    if desc_col is None:
        out["description"] = pd.NA
    out = out.dropna(subset=["cost_code"]).reset_index(drop=True)
    return out


