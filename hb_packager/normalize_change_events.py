from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import chardet
import pandas as pd

from .header_repair import extract_clean_cost_code
from .utils import safe_number


CANONICAL_COLUMNS: List[str] = [
    "change_event_id",
    "change_event_title",
    "vendor",
    "cost_code",
    "cost_type",
    "scope",
    "rfq_number",
    "revenue_rom",
    "prime_pco",
    "latest_price_prime",
    "cost_rom",
    "commitment",
    "latest_cost",
    "over_under",
    "budget_modification",
    # derived
    "pending_owner_exposure",
    "pending_cost_exposure",
]


_HEADER_MAP = {
    # change event identifiers
    "event #": "change_event_id",
    "event # id": "change_event_id",
    "event id": "change_event_id",
    "event title": "change_event_title",
    "title": "change_event_title",
    "rfq": "rfq_number",
    # vendor
    "vendor": "vendor",
    "company": "vendor",
    # description/scope
    "description": "scope",
    "scope": "scope",
    # cost code
    "cost code": "cost_code",
    "cost_code": "cost_code",
    # cost type
    "cost type": "cost_type",
    "type": "cost_type",
    # numeric amounts
    "revenue rom": "revenue_rom",
    "prime pco": "prime_pco",
    "latest price (prime)": "latest_price_prime",
    "latest price prime": "latest_price_prime",
    "cost rom": "cost_rom",
    "commitment": "commitment",
    "latest cost": "latest_cost",
    "over/(under)": "over_under",
    "over/under": "over_under",
    "budget modification": "budget_modification",
}


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return " ".join(s.replace("_", " ").split())


def _detect_encoding(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            raw = f.read(400_000)
        enc = chardet.detect(raw).get("encoding")
        return enc or "utf-8"
    except Exception:
        return "utf-8"


def _coalesce_columns(df: pd.DataFrame, target_name: str, candidate_headers: List[str]) -> pd.Series:
    """Coalesce multiple duplicate columns into a single Series.

    target_name is semantic only; function returns a merged Series.
    candidate_headers are matched by normalized label equality.
    """
    if df is None or df.empty:
        return pd.Series(dtype=object)

    # Find all columns whose normalized header equals any candidate
    cols: List[str] = []
    norm_candidates = {_norm(h) for h in candidate_headers}
    for col in df.columns:
        if _norm(str(col)) in norm_candidates:
            cols.append(str(col))

    if not cols:
        return pd.Series([None] * len(df))

    block = df.loc[:, cols]
    merged = block.bfill(axis=1).iloc[:, 0]
    return merged


def _rename_headers(columns: List[str]) -> Dict[str, str]:
    rename: Dict[str, str] = {}
    for col in columns:
        key = _norm(str(col))
        canon = _HEADER_MAP.get(key)
        rename[col] = canon if canon else key.replace(" ", "_")
    return rename


def normalize_change_events(path: str, knowledge: Dict[str, Any] | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    p = Path(path)
    enc = _detect_encoding(p)
    warnings: List[str] = []

    try:
        df = pd.read_csv(p, encoding=enc)
    except Exception as exc:
        warnings.append(f"failed to read csv: {exc}")
        try:
            df = pd.read_csv(p, encoding="utf-8", errors="replace")
        except Exception:
            # return empty structures
            empty = pd.DataFrame(columns=CANONICAL_COLUMNS)
            return empty, empty, empty, {"row_count": 0, "columns_seen": [], "warnings": warnings}

    # Rename headers to canonical where possible
    df = df.rename(columns=_rename_headers(list(df.columns)))

    # Collapse duplicate cost code fields
    if "cost_code" not in df.columns:
        series = _coalesce_columns(df, "cost_code", ["cost code", "cost_code"])
        df["cost_code"] = series
    else:
        # pandas may have read duplicates; coalesce any other columns matching 'cost code'
        series = _coalesce_columns(df, "cost_code", ["cost code", "cost_code"])
        # fillna only to avoid overwriting existing populated entries
        df["cost_code"] = df["cost_code"].fillna(series)

    # Extract clean NN-NN-NNN code (including embedded forms)
    df["cost_code"] = df["cost_code"].map(lambda x: extract_clean_cost_code(x))

    # If still missing, try scanning other textual columns for an embedded code
    if df["cost_code"].isna().any():
        text_cols = [c for c in df.columns if c not in ("cost_code",)]
        def scan_row(row: pd.Series) -> Any:
            if pd.notna(row.get("cost_code")):
                return row.get("cost_code")
            for c in text_cols:
                try:
                    val = row.get(c)
                    code = extract_clean_cost_code(val)
                    if code:
                        return code
                except Exception:
                    continue
            return None
        df["cost_code"] = df.apply(scan_row, axis=1)

    # Map numerical fields
    numeric_fields = [
        "revenue_rom",
        "prime_pco",
        "latest_price_prime",
        "cost_rom",
        "commitment",
        "latest_cost",
        "over_under",
        "budget_modification",
    ]
    for col in numeric_fields:
        if col in df.columns:
            df[col] = [safe_number(v) for v in df[col]]

    # Derived exposures
    df["pending_owner_exposure"] = df.get("prime_pco")
    df.loc[df["pending_owner_exposure"].isna(), "pending_owner_exposure"] = df.get("revenue_rom")

    df["pending_cost_exposure"] = df.get("cost_rom")
    df.loc[df["pending_cost_exposure"].isna(), "pending_cost_exposure"] = df.get("latest_cost")

    # Ensure all canonical columns exist
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Reorder
    df_norm = df[CANONICAL_COLUMNS].copy()

    # Build rollups
    def _roll(field: str) -> pd.DataFrame:
        if "cost_code" not in df_norm.columns:
            return pd.DataFrame(columns=["cost_code", field])
        grp = df_norm.groupby("cost_code", dropna=True)[field].sum(min_count=1)
        return grp.reset_index().rename(columns={field: "amount"})

    roll_owner = _roll("pending_owner_exposure")
    roll_cost = _roll("pending_cost_exposure")

    report = {
        "row_count": int(len(df_norm)),
        "columns_seen": list(df.columns),
        "warnings": warnings,
    }
    return df_norm, roll_owner, roll_cost, report


