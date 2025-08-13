from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .utils import EMBEDDED_COST_CODE_RE


def _try_import_parsers():
    try:
        import xerparser  # type: ignore
        return "xerparser", xerparser
    except Exception:
        pass
    try:
        import p6xer  # type: ignore
        return "p6xer", p6xer
    except Exception:
        pass
    return None, None


def _extract_acct_cost_code(acct_id: str) -> Optional[str]:
    if not acct_id:
        return None
    m = EMBEDDED_COST_CODE_RE.search(str(acct_id))
    return m.group(1) if m else None


def normalize_xer(path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    parser_name, mod = _try_import_parsers()
    if mod is None:
        # Return empty df and a warning in report
        cols = [
            "project_id",
            "data_date",
            "wbs_id",
            "task_id",
            "resource_id",
            "cost_code",
            "budget_qty",
            "actual_qty",
        ]
        return pd.DataFrame(columns=cols), {"warnings": ["No XER parser installed (xerparser or p6xer)"]}

    p = Path(path)
    records: List[Dict[str, Any]] = []
    try:
        if parser_name == "xerparser":
            # xerparser API variants
            project = None
            if hasattr(mod, "parse"):
                project = mod.parse(str(p))  # type: ignore[attr-defined]
            elif hasattr(mod, "XERParser"):
                parser = mod.XERParser(str(p))  # type: ignore[attr-defined]
                project = parser.project if hasattr(parser, "project") else None
            elif hasattr(mod, "XERReader"):
                reader = mod.XERReader()  # type: ignore[attr-defined]
                project = reader.read(str(p))

            if project is None:
                return pd.DataFrame(columns=[
                    "project_id","data_date","wbs_id","task_id","resource_id","cost_code","budget_qty","actual_qty"
                ]), {"warnings": ["xerparser present but unsupported API; try installing p6xer instead"]}

            data_date = getattr(project, "data_date", None)
            proj_id = getattr(project, "proj_id", None) or getattr(project, "id", None)
            rsrc_list = getattr(project, "task_resources", []) or getattr(project, "resources", []) or []
            for r in rsrc_list:
                row = {
                    "project_id": proj_id,
                    "data_date": data_date,
                    "wbs_id": getattr(r, "wbs_id", None),
                    "task_id": getattr(r, "task_id", None),
                    "resource_id": getattr(r, "rsrc_id", None) or getattr(r, "resource_id", None),
                    "cost_code": _extract_acct_cost_code(getattr(r, "acct_id", "") or getattr(r, "account_id", "")),
                    "budget_qty": getattr(r, "budget_qty", None) or getattr(r, "target_qty", None),
                    "actual_qty": getattr(r, "actual_qty", None) or getattr(r, "act_qty", None),
                }
                records.append(row)
        elif parser_name == "p6xer":
            # p6xer usage: it returns dicts of tables
            data = mod.parse(str(p))
            proj = data.get("PROJECT", [{}])[0] if isinstance(data.get("PROJECT"), list) else {}
            data_date = proj.get("data_date") or proj.get("last_recalc_date")
            proj_id = proj.get("proj_id") or proj.get("id")
            rsrc = data.get("TASKRSRC", [])
            for r in rsrc:
                row = {
                    "project_id": proj_id,
                    "data_date": data_date,
                    "wbs_id": r.get("wbs_id"),
                    "task_id": r.get("task_id"),
                    "resource_id": r.get("rsrc_id"),
                    "cost_code": _extract_acct_cost_code(r.get("acct_id")),
                    "budget_qty": r.get("target_qty") or r.get("budget_qty"),
                    "actual_qty": r.get("act_qty") or r.get("actual_qty"),
                }
                records.append(row)
    except Exception as exc:
        return pd.DataFrame(columns=[
            "project_id","data_date","wbs_id","task_id","resource_id","cost_code","budget_qty","actual_qty"
        ]), {"warnings": [f"XER parse failed: {exc}"]}

    # If we still have no records (unsupported xerparser API), try a lightweight built-in parser for TASKRSRC
    if not records:
        try:
            data = _parse_xer_text(Path(path))
            proj = (data.get("PROJECT") or [])
            proj_row = proj[0] if isinstance(proj, list) and proj else {}
            proj_id = proj_row.get("proj_id") or proj_row.get("id")
            data_date = proj_row.get("data_date") or proj_row.get("last_recalc_date")
            for r in data.get("TASKRSRC", []):
                row = {
                    "project_id": proj_id,
                    "data_date": data_date,
                    "wbs_id": r.get("wbs_id"),
                    "task_id": r.get("task_id"),
                    "resource_id": r.get("rsrc_id"),
                    "cost_code": _extract_acct_cost_code(r.get("acct_id")),
                    "budget_qty": r.get("target_qty") or r.get("budget_qty"),
                    "actual_qty": r.get("act_qty") or r.get("actual_qty"),
                }
                records.append(row)
        except Exception as exc:
            return pd.DataFrame(columns=[
                "project_id","data_date","wbs_id","task_id","resource_id","cost_code","budget_qty","actual_qty"
            ]), {"warnings": [f"XER parse failed (fallback): {exc}"]}

    cols = [
        "project_id",
        "data_date",
        "wbs_id",
        "task_id",
        "resource_id",
        "cost_code",
        "budget_qty",
        "actual_qty",
    ]
    df = pd.DataFrame.from_records(records, columns=cols)
    return df, {"rows": int(len(df)), "parser": parser_name}


def _parse_xer_text(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Very small XER text parser for P6 .xer files.

    Supports sections like:
      %T <TABLE>
      %F <FIELD1>\t<FIELD2> ...
      %R <VALUE1>\t<VALUE2> ...
    Returns a dict of table_name -> list of row dicts.
    """
    tables: Dict[str, List[Dict[str, Any]]] = {}
    current_table: Optional[str] = None
    headers: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n\r")
            if not line:
                continue
            if line.startswith("%T "):
                current_table = line[3:].strip()
                headers = []
                if current_table not in tables:
                    tables[current_table] = []
            elif line.startswith("%F ") and current_table:
                headers = [h.strip() for h in line[3:].split("\t")]
            elif line.startswith("%R ") and current_table and headers:
                values = [v for v in line[3:].split("\t")]
                row = {headers[i]: (values[i] if i < len(values) else None) for i in range(len(headers))}
                tables[current_table].append(row)
            else:
                continue
    return tables



# ----------------------------
# Lightweight XER parsing utilities
# ----------------------------

def load_xer(path: str) -> Dict[str, pd.DataFrame]:
    """Parse a Primavera P6 .xer file into data frames.

    The XER format is a tab-delimited text file with control records:
      - %T <TABLE>
      - %F <FIELD_1> <FIELD_2> ...
      - %R <VALUE_1> <VALUE_2> ...

    Returns a mapping of table name -> pandas.DataFrame. Missing tables are
    simply absent from the returned dict.
    """
    tables_records: Dict[str, List[Dict[str, Any]]] = {}
    tables_columns: Dict[str, List[str]] = {}

    p = Path(path)
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        current_table: Optional[str] = None
        current_columns: Optional[List[str]] = None

        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            # Tokenize by TAB; P6 uses TAB as delimiter for %F and %R rows
            parts = line.split("\t")
            if not parts:
                continue

            tag = parts[0].strip()
            if tag == "%T":
                # New table section
                current_table = (parts[1].strip() if len(parts) > 1 else "").upper()
                if not current_table:
                    current_table = None
                    current_columns = None
                    continue
                tables_records.setdefault(current_table, [])
                tables_columns.setdefault(current_table, [])
                current_columns = None
            elif tag == "%F":
                # Field definitions for current table
                if current_table is None:
                    continue
                cols = [c.strip() for c in parts[1:]]
                tables_columns[current_table] = cols
                current_columns = cols
            elif tag == "%R":
                # Row values for current table
                if current_table is None:
                    continue
                values = parts[1:]
                cols = current_columns or [f"col_{i}" for i in range(len(values))]
                # Ensure we have equal length by padding with Nones
                if len(values) < len(cols):
                    values = values + [None] * (len(cols) - len(values))
                elif len(values) > len(cols):
                    # Extend columns if we encountered more values than fields
                    extra = [f"col_{i}" for i in range(len(cols), len(values))]
                    cols = cols + extra
                    if not current_columns:
                        current_columns = cols
                    tables_columns[current_table] = cols
                row = {col: values[i] for i, col in enumerate(cols)}
                tables_records[current_table].append(row)
            else:
                # Unknown line type; ignore
                continue

    # Build DataFrames; only include tables with records
    tables: Dict[str, pd.DataFrame] = {}
    for tname, recs in tables_records.items():
        cols = tables_columns.get(tname) or list({k for r in recs for k in r.keys()})
        df = pd.DataFrame.from_records(recs, columns=cols)
        tables[tname] = df

    return tables


def build_model(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Construct a thin schedule model summary from XER tables.

    - has_baseline: True if PROJECT.cur_baseline_id exists or TASK has any
      baseline date columns populated.
    - data_date: PROJECT.data_date if present (first non-empty value).
    - tables: passthrough of parsed tables
    - columns: mapping of table -> list of column names
    """
    project = tables.get("PROJECT")
    task = tables.get("TASK")

    # data_date detection
    data_date: Optional[Any] = None
    if isinstance(project, pd.DataFrame) and not project.empty:
        for candidate in ("data_date", "last_recalc_date", "last_update_date", "last_updated_date"):
            if candidate in project.columns:
                series = project[candidate]
                non_null = series[series.notna() & (series.astype(str).str.strip() != "")]
                if not non_null.empty:
                    data_date = non_null.iloc[0]
                    break

    # baseline detection
    has_baseline = False
    if isinstance(project, pd.DataFrame) and "cur_baseline_id" in project.columns:
        try:
            cur_bl = project["cur_baseline_id"].fillna("").astype(str).str.strip()
            has_baseline = bool((cur_bl != "").any())
        except Exception:
            has_baseline = has_baseline or False

    if not has_baseline and isinstance(task, pd.DataFrame) and not task.empty:
        # Look for any baseline-related date columns with data
        baseline_like = [c for c in task.columns if ("bl" in c.lower()) or ("baseline" in c.lower())]
        for col in baseline_like:
            try:
                s = task[col]
                non_null = s[s.notna() & (s.astype(str).str.strip() != "")]
                if not non_null.empty:
                    has_baseline = True
                    break
            except Exception:
                continue

    columns_map: Dict[str, List[str]] = {t: list(df.columns) for t, df in tables.items()}

    model: Dict[str, Any] = {
        "has_baseline": bool(has_baseline),
        "data_date": data_date,
        "tables": tables,
        "columns": columns_map,
    }
    return model


def require(model: Dict[str, Any], needs: Dict[str, List[str]]) -> Tuple[bool, List[str]]:
    """Validate that required columns exist in the model's tables.

    Returns (ok, missing_list). Missing entries are qualified as
    "TABLE.COLUMN" strings.
    """
    missing: List[str] = []
    tables: Dict[str, pd.DataFrame] = model.get("tables", {}) or {}

    for table_name, cols in (needs or {}).items():
        df = tables.get(table_name)
        existing_cols = set(df.columns) if isinstance(df, pd.DataFrame) else set()
        for c in cols or []:
            if c not in existing_cols:
                missing.append(f"{table_name}.{c}")

    ok = len(missing) == 0
    return ok, missing

