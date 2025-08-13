from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from .utils import EMBEDDED_COST_CODE_RE


def _ensure_cost_code_from_budget(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["cost_code", "description"])  # minimal
    tmp = df.copy()
    if "cost_code" not in tmp.columns:
        if "budget_code" in tmp.columns:
            tmp["cost_code"] = tmp["budget_code"].astype(str).map(
                lambda s: (EMBEDDED_COST_CODE_RE.search(s).group(1) if EMBEDDED_COST_CODE_RE.search(s) else None)
            )
    if "description" not in tmp.columns:
        tmp["description"] = pd.NA
    return tmp


def _ensure_cost_code_from_jchr(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["cost_code", "description"])  # minimal
    tmp = df.copy()
    if "cost_code" not in tmp.columns:
        src_col = None
        for candidate in ("division_or_code", "code", "division"):
            if candidate in tmp.columns:
                src_col = candidate
                break
        if src_col:
            tmp["cost_code"] = tmp[src_col].astype(str).map(
                lambda s: (EMBEDDED_COST_CODE_RE.search(s).group(1) if EMBEDDED_COST_CODE_RE.search(s) else None)
            )
    if "description" not in tmp.columns:
        tmp["description"] = pd.NA
    return tmp


def build_master(
    forecast_df: pd.DataFrame | None,
    budget_df: pd.DataFrame | None,
    jchr_df: pd.DataFrame | None,
    knowledge: Dict[str, Any] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Outer-join across sources at cost_code level; compute coverage and unmapped lists."""

    f = forecast_df.copy() if isinstance(forecast_df, pd.DataFrame) else pd.DataFrame()
    b = _ensure_cost_code_from_budget(budget_df)
    j = _ensure_cost_code_from_jchr(jchr_df)

    # Coverage per source
    def coverage(df: pd.DataFrame, key: str) -> float:
        if df is None or df.empty or key not in df.columns:
            return 0.0
        total = len(df)
        if total == 0:
            return 0.0
        non_null = df[key].notna().sum()
        return round((non_null / total) * 100.0, 2)

    cov = {
        "forecast": coverage(f, "cost_code"),
        "budget": coverage(b, "cost_code"),
        "jchr": coverage(j, "cost_code"),
    }

    # Unmapped lists (missing cost_code)
    unmapped = {
        "forecast": [],
        "budget": [],
        "jchr": [],
    }
    if isinstance(f, pd.DataFrame) and not f.empty:
        if "cost_code" in f.columns:
            unmapped["forecast"] = list(f.loc[f["cost_code"].isna()].index.astype(int))
    if isinstance(b, pd.DataFrame) and not b.empty:
        if "cost_code" in b.columns:
            unmapped["budget"] = list(b.loc[b["cost_code"].isna()].index.astype(int))
    if isinstance(j, pd.DataFrame) and not j.empty:
        if "cost_code" in j.columns:
            unmapped["jchr"] = list(j.loc[j["cost_code"].isna()].index.astype(int))

    # Build master - choose a few value columns if present
    f_sel = pd.DataFrame()
    if isinstance(f, pd.DataFrame) and not f.empty:
        cols = [c for c in ["cost_code", "description", "forecast_eac", "revised_budget", "actuals_to_date"] if c in f.columns]
        if cols:
            f_sel = f[cols].copy()
    b_sel = pd.DataFrame()
    if isinstance(b, pd.DataFrame) and not b.empty:
        cols = [c for c in ["cost_code", "description", "revised_budget", "original_budget_amount"] if c in b.columns]
        if cols:
            b_sel = b[cols].copy()
            # avoid duplicate revised_budget names
            if "revised_budget" in b_sel.columns and "revised_budget" in f_sel.columns:
                b_sel = b_sel.rename(columns={"revised_budget": "budget_revised_budget"})
    j_sel = pd.DataFrame()
    if isinstance(j, pd.DataFrame) and not j.empty:
        cols = [c for c in ["cost_code", "category", "cost_to_date"] if c in j.columns]
        if cols:
            j_sel = j[cols].copy()
            if "cost_to_date" in j_sel.columns:
                j_sel = j_sel.rename(columns={"cost_to_date": "jchr_cost_to_date"})

    master = pd.DataFrame(columns=["cost_code", "description"]).copy()
    if not f_sel.empty:
        master = pd.merge(master, f_sel, on=["cost_code", "description"], how="outer")
    else:
        master = master.copy()
    if not b_sel.empty:
        master = pd.merge(master, b_sel, on="cost_code", how="outer")
    if not j_sel.empty:
        master = pd.merge(master, j_sel, on="cost_code", how="outer")

    # Order columns: cost_code, description, rest
    cols_order = [c for c in master.columns if c in ("cost_code", "description")] + [c for c in master.columns if c not in ("cost_code", "description")]
    master = master[cols_order].sort_values(by=["cost_code"], na_position="last").reset_index(drop=True)

    report = {
        "coverage_percent": cov,
        "unmapped_indexes": unmapped,
        "rows": int(len(master)),
    }
    return master, report


