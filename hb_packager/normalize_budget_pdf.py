from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from .header_repair import promote_header
from .synonyms import normalize_header
from .utils import EMBEDDED_COST_CODE_RE, safe_number


TARGET_COLUMNS = [
    "budget_code",
    "description",
    "original_budget_amount",
    "budget_modifications",
    "approved_cos",
    "revised_budget",
    "pending_budget_changes",
    "projected_budget",
    "committed_costs",
    "commitment_invoiced",
    "erp_direct_costs",
    "erp_job_to_date_costs",
    "pending_cost_changes",
    "projected_costs",
    "estimated_cost_at_completion",
    "forecast_to_complete",
    "projected_over_under",
]


BUDGET_BASE_SYNONYMS: Dict[str, str] = {
    "budget code": "budget_code",
    "code": "budget_code",
    "description": "description",
    "desc": "description",
    "original budget": "original_budget_amount",
    "orig budget": "original_budget_amount",
    "budget modifications": "budget_modifications",
    "approved cos": "approved_cos",
    "approved co": "approved_cos",
    "revised budget": "revised_budget",
    "pending budget changes": "pending_budget_changes",
    "projected budget": "projected_budget",
    "committed costs": "committed_costs",
    "commitment invoiced": "commitment_invoiced",
    "erp direct costs": "erp_direct_costs",
    "erp job to date costs": "erp_job_to_date_costs",
    "pending cost changes": "pending_cost_changes",
    "projected costs": "projected_costs",
    "estimated cost at completion": "estimated_cost_at_completion",
    "forecast to complete": "forecast_to_complete",
    "projected over/(under)": "projected_over_under",
    "projected over under": "projected_over_under",
}


def _knowledge_to_syn_block(knowledge_or_syn: Dict[str, Any] | None) -> Dict[str, str]:
    if not knowledge_or_syn:
        return {}
    # Accept either full knowledge or flat synonyms dict
    if "synonyms" in knowledge_or_syn:
        block = knowledge_or_syn["synonyms"].get("budget") or {}
        return {str(k): str(v) for k, v in block.items()} if isinstance(block, dict) else {}
    return {str(k): str(v) for k, v in knowledge_or_syn.items()}


def _rename_headers(columns: Iterable[str], knowledge_or_syn: Dict[str, Any] | None) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    syn = dict(BUDGET_BASE_SYNONYMS)
    user_syn = _knowledge_to_syn_block(knowledge_or_syn)
    syn.update(user_syn)

    rename: Dict[str, str] = {}
    report: Dict[str, Dict[str, Any]] = {}
    for col in columns:
        canon, score, source = normalize_header(str(col), syn, fuzzy_threshold=85)
        canon = canon.replace(" ", "_")
        rename[str(col)] = canon
        report[str(col)] = {"canonical": canon, "score": score, "source": source}
    return rename, report


def _extract_tables_pdf(path: Path) -> List[pd.DataFrame]:
    import pdfplumber  # defer heavy import

    frames: List[pd.DataFrame] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            for tbl in tables:
                if not tbl or not any(any(cell for cell in row) for row in tbl):
                    continue
                df = pd.DataFrame(tbl)
                frames.append(df)
    return frames


def _extract_lines_pdf(path: Path) -> List[str]:
    import pdfplumber  # defer heavy import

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


def _parse_lines_fallback(lines: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ln in lines:
        m = EMBEDDED_COST_CODE_RE.search(ln)
        if not m:
            continue
        # Full token with embedded code
        # Try to capture the broader token around embedded match: split on spaces
        tokens = ln.split()
        budget_code = None
        for t in tokens:
            if EMBEDDED_COST_CODE_RE.search(t):
                budget_code = t
                break
        # description as the line without the code token
        desc = ln
        if budget_code:
            desc = ln.replace(budget_code, "").strip(" -:|\t")
        # Try to find a numeric amount token
        amount_val: Optional[float] = None
        for t in reversed(tokens):
            val = safe_number(t)
            if val is not None:
                amount_val = val
                break
        rows.append({
            "budget_code": budget_code or m.group(0),
            "description": desc,
            "original_budget_amount": amount_val,
        })
    if not rows:
        return pd.DataFrame(columns=TARGET_COLUMNS)
    df = pd.DataFrame(rows)
    return df


def normalize_budget_pdf(path: str, knowledge: Dict[str, Any] | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    p = Path(path)
    parse_warnings: List[str] = []

    # Attempt table extraction first
    frames = []
    try:
        frames = _extract_tables_pdf(p)
    except Exception as exc:
        parse_warnings.append(f"table extraction failed: {exc}")

    df_all: Optional[pd.DataFrame] = None
    header_map: Dict[str, Dict[str, Any]] = {}

    if frames:
        # Stitch tables vertically
        try:
            df_all = pd.concat(frames, ignore_index=True)
        except Exception:
            # fallback to first non-empty
            df_all = next((f for f in frames if not f.empty), None)

        if df_all is not None and not df_all.empty:
            # Promote header and rename by knowledge
            df_all, used_row = promote_header(df_all, max_rows=min(20, len(df_all)))
            rename, header_map = _rename_headers(df_all.columns, knowledge)
            df_all = df_all.rename(columns=rename)

    # If table extraction failed or empty, fallback to text parsing
    if df_all is None or df_all.empty:
        try:
            lines = _extract_lines_pdf(p)
        except Exception as exc:
            parse_warnings.append(f"text extraction failed: {exc}")
            lines = []
        df_all = _parse_lines_fallback(lines)
        if df_all.empty:
            parse_warnings.append("no parseable rows found in PDF")

    # Reduce/expand to target columns
    out = pd.DataFrame(columns=TARGET_COLUMNS)
    for col in TARGET_COLUMNS:
        if col in df_all.columns:
            out[col] = df_all[col]
        else:
            out[col] = pd.NA

    # Coerce numeric columns
    numeric_cols = [c for c in TARGET_COLUMNS if c not in ("budget_code", "description")]
    for c in numeric_cols:
        out[c] = [safe_number(v) for v in out[c]]

    # Final cleanup: drop completely empty rows except code/description check
    def _row_is_empty(row: pd.Series) -> bool:
        return pd.isna(row.get("budget_code")) and pd.isna(row.get("description"))

    if not out.empty:
        out = out.loc[~out.apply(_row_is_empty, axis=1)].reset_index(drop=True)

    report = {
        "header_map": header_map,
        "row_count": int(len(out)),
        "parse_warnings": parse_warnings,
    }
    return out, report


