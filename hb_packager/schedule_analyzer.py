from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Callable

import pandas as pd
import networkx as nx
import json
import traceback

from .utils import load_yaml_safe


@dataclass
class ScheduleThresholds:
    logic_density_min: float = 1.2
    open_ends_max_ratio: float = 0.05
    dangling_max_ratio: float = 0.05
    isolates_max_ratio: float = 0.01
    must_be_acyclic: bool = True

    @staticmethod
    def from_mapping(data: Optional[Dict[str, Any]]) -> "ScheduleThresholds":
        if not isinstance(data, dict):
            return ScheduleThresholds()
        return ScheduleThresholds(
            logic_density_min=float(data.get("logic_density_min", 1.2)),
            open_ends_max_ratio=float(data.get("open_ends_max_ratio", 0.05)),
            dangling_max_ratio=float(data.get("dangling_max_ratio", 0.05)),
            isolates_max_ratio=float(data.get("isolates_max_ratio", 0.01)),
            must_be_acyclic=bool(data.get("must_be_acyclic", True)),
        )


def load_thresholds(path: Optional[str]) -> ScheduleThresholds:
    if not path:
        return ScheduleThresholds()
    try:
        data = load_yaml_safe(path)
        return ScheduleThresholds.from_mapping(data)
    except Exception:
        return ScheduleThresholds()


def _build_graph(tasks_df: pd.DataFrame, relationships_df: Optional[pd.DataFrame]) -> nx.DiGraph:
    graph = nx.DiGraph()
    if tasks_df is not None and not tasks_df.empty:
        task_ids = [str(t) for t in tasks_df.get("task_id", pd.Series(dtype=object)).fillna("") if str(t) != ""]
        graph.add_nodes_from(task_ids)

    if relationships_df is not None and not relationships_df.empty:
        pred_col = None
        succ_col = None
        for cand in ("pred", "predecessor", "pred_task_id", "predecessor_task_id"):
            if cand in relationships_df.columns:
                pred_col = cand
                break
        for cand in ("succ", "successor", "succ_task_id", "successor_task_id"):
            if cand in relationships_df.columns:
                succ_col = cand
                break
        if pred_col and succ_col:
            for _, row in relationships_df.iterrows():
                u = str(row.get(pred_col, "")).strip()
                v = str(row.get(succ_col, "")).strip()
                if not u or not v:
                    continue
                graph.add_edge(u, v)

    return graph


def analyze_schedule(
    tasks_df: pd.DataFrame,
    relationships_df: Optional[pd.DataFrame] = None,
    thresholds: Optional[ScheduleThresholds] = None,
) -> Dict[str, Any]:
    thresholds = thresholds or ScheduleThresholds()

    graph = _build_graph(tasks_df, relationships_df)
    num_tasks = int(graph.number_of_nodes())
    num_links = int(graph.number_of_edges())
    logic_density = (num_links / num_tasks) if num_tasks > 0 else 0.0

    predecessors_count = {n: 0 for n in graph.nodes}
    successors_count = {n: 0 for n in graph.nodes}
    for u, v in graph.edges:
        successors_count[u] = successors_count.get(u, 0) + 1
        predecessors_count[v] = predecessors_count.get(v, 0) + 1

    num_no_preds = sum(1 for n in graph.nodes if predecessors_count.get(n, 0) == 0)
    num_no_succs = sum(1 for n in graph.nodes if successors_count.get(n, 0) == 0)
    num_open_ends = num_no_preds + num_no_succs

    open_ends_ratio = (num_open_ends / max(num_tasks, 1))
    dangling_ratio = (
        sum(1 for n in graph.nodes if predecessors_count.get(n, 0) == 0 or successors_count.get(n, 0) == 0)
        / max(num_tasks, 1)
    )

    isolates = [n for n in graph.nodes if predecessors_count.get(n, 0) == 0 and successors_count.get(n, 0) == 0]
    isolates_ratio = (len(isolates) / max(num_tasks, 1))

    has_cycles = False
    if num_links > 0 and num_tasks > 0:
        try:
            has_cycles = not nx.is_directed_acyclic_graph(graph)
        except Exception:
            has_cycles = False

    metrics: Dict[str, Any] = {
        "num_tasks": num_tasks,
        "num_links": num_links,
        "logic_density": round(logic_density, 3),
        "open_ends_ratio": round(open_ends_ratio, 3),
        "dangling_ratio": round(dangling_ratio, 3),
        "isolates_ratio": round(isolates_ratio, 3),
        "has_cycles": has_cycles,
    }

    violations: List[str] = []
    if logic_density < thresholds.logic_density_min:
        violations.append(
            f"Logic density {logic_density:.2f} below minimum {thresholds.logic_density_min:.2f}"
        )
    if open_ends_ratio > thresholds.open_ends_max_ratio:
        violations.append(
            f"Open ends ratio {open_ends_ratio:.2%} exceeds {thresholds.open_ends_max_ratio:.2%}"
        )
    if dangling_ratio > thresholds.dangling_max_ratio:
        violations.append(
            f"Dangling ratio {dangling_ratio:.2%} exceeds {thresholds.dangling_max_ratio:.2%}"
        )
    if isolates_ratio > thresholds.isolates_max_ratio:
        violations.append(
            f"Isolates ratio {isolates_ratio:.2%} exceeds {thresholds.isolates_max_ratio:.2%}"
        )
    if thresholds.must_be_acyclic and has_cycles:
        violations.append("Schedule network contains cycles")

    return {
        "metrics": metrics,
        "violations": violations,
        "thresholds": thresholds.__dict__,
    }


# --------------------------------------------------------------------------------------
# Result schema helpers
# --------------------------------------------------------------------------------------

def _base_result(category: str) -> Dict[str, Any]:
    return {
        "category": category,
        "status": "ok",
        "artifacts": [],
        "missing": [],
        "notes": [],
        "metrics": {},
    }


def write_csv(df: Optional[pd.DataFrame], path: Path, headers_only_ok: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is None:
        if headers_only_ok:
            pd.DataFrame().to_csv(path, index=False)
        else:
            path.write_text("")
        return
    if df.empty and headers_only_ok:
        df.head(0).to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)


# --------------------------------------------------------------------------------------
# Analyzer implementations (lightweight, tolerant)
# --------------------------------------------------------------------------------------

def _df(model: Dict[str, Any], table: str) -> Optional[pd.DataFrame]:
    tables = model.get("tables", {}) or {}
    df = tables.get(table)
    if isinstance(df, pd.DataFrame):
        return df
    return None


def _require(model: Dict[str, Any], needs: Dict[str, List[str]]) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    tables: Dict[str, pd.DataFrame] = model.get("tables", {}) or {}
    for table, cols in (needs or {}).items():
        df = tables.get(table)
        existing = set(df.columns) if isinstance(df, pd.DataFrame) else set()
        for c in cols or []:
            if c not in existing:
                missing.append(f"{table}.{c}")
    return (len(missing) == 0), missing


def analyze_critical_path_integrity(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Critical path integrity")

    # Helpers for flexible column resolution
    def _match_col(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        want = base.lower()
        candidates = [base] + aliases
        cols_lower = {c.lower(): c for c in df.columns}
        # exact (case-insensitive) first
        for cand in candidates:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        # heuristic: allow suffixed/prefixed variants
        for c in df.columns:
            lc = c.lower()
            if lc == want:
                return c
            if lc.startswith(want + "_") or lc.endswith("_" + want) or lc.replace("_", "") == want:
                return c
        return None

    def _resolve(table: str, specs: List[str]) -> Tuple[Dict[str, str], List[str]]:
        df = _df(model, table)
        mapping: Dict[str, str] = {}
        missing: List[str] = []
        if df is None:
            # all required columns are missing if table missing
            for s in specs:
                if not s.endswith("?"):
                    missing.append(f"{table}.{s}")
            return mapping, missing
        alias_map: Dict[str, List[str]] = {
            "task_id": ["taskid", "succ_task_id", "activity_id", "task_code"],
            "total_float": ["tot_float", "total_float_hr_cnt", "totalfloat"],
            "driving_path_flag": ["driving_flag", "driving", "is_driving"],
            "remain_dur": ["remain_dur_hr_cnt", "remaining_duration", "remain_drtn_hr_cnt"],
            "act_start": ["act_start_date", "act_start_dt", "act_start_dttm"],
            "act_end": ["act_end_date", "act_end_dt", "act_end_dttm"],
            "pred_task_id": ["pred_id"],
            "pred_type": ["rel_type", "relationship_type"],
            "name": ["task_name", "task_name_", "actv_name"],
            "clndr_id": ["task_clndr_id"],
        }
        for spec in specs:
            optional = spec.endswith("?")
            base = spec[:-1] if optional else spec
            aliases = alias_map.get(base, [])
            found = _match_col(df, base, aliases)
            if found:
                mapping[base] = found
            elif not optional:
                missing.append(f"{table}.{base}")
        return mapping, missing

    needed = {
        "TASK": [
            "task_id",
            "total_float",
            "driving_path_flag?",
            "remain_dur?",
            "act_start?",
            "act_end?",
        ],
        "TASKPRED": ["pred_task_id", "task_id", "pred_type?"],
        "CALENDAR": ["clndr_id", "name"],
    }

    resolved: Dict[str, Dict[str, str]] = {}
    missing_all: List[str] = []
    for table, cols in needed.items():
        mapping, miss = _resolve(table, cols)
        resolved[table] = mapping
        missing_all.extend(miss)

    if missing_all:
        res["status"] = "skipped"
        res["missing"] = missing_all
        res["notes"].append("Provide TASK, TASKPRED, CALENDAR")
        return res

    tdf = _df(model, "TASK")
    rdf = _df(model, "TASKPRED")
    cdf = _df(model, "CALENDAR")

    # Determine CP set
    tf_col = resolved["TASK"].get("total_float")
    lp_col = next((c for k, c in resolved["TASK"].items() if k == "longest_path_flag"), None)
    if lp_col is None:
        lp_col = next((c for c in tdf.columns if c.lower() in {"longest_path_flag", "longest_flag"}), None)

    if lp_col and lp_col in tdf.columns:
        flags = tdf[lp_col].astype(str).str.strip().str.lower()
        cp_mask = flags.isin(["1", "y", "true", "t"])
    else:
        tf_series = pd.to_numeric(tdf[tf_col], errors="coerce")
        cp_mask = tf_series <= 0

    cp_df = tdf.loc[cp_mask].copy()

    # Duration days
    dur_col = resolved["TASK"].get("remain_dur")
    if not dur_col:
        for cand in ["remain_dur", "remain_dur_hr_cnt", "remaining_duration", "orig_dur", "dur", "drtn_hr_cnt"]:
            if cand in tdf.columns:
                dur_col = cand
                break
    if dur_col:
        cp_df["dur_days"] = pd.to_numeric(cp_df[dur_col], errors="coerce")
    else:
        cp_df["dur_days"] = pd.Series([None] * len(cp_df))

    # Task name
    name_col = None
    for cand in [resolved["TASK"].get("name"), "task_name", "name", "actv_name", "task_name_"]:
        if cand and cand in tdf.columns:
            name_col = cand
            break
    if name_col is None:
        name_col = next((c for c in tdf.columns if c.lower().endswith("name")), None)

    # Calendar join
    cal_id_col = None
    for cand in ["clndr_id", "task_clndr_id"]:
        if cand in tdf.columns:
            cal_id_col = cand
            break
    cal_name_col = None
    if cdf is not None:
        if "name" in cdf.columns:
            cal_name_col = "name"
        elif "clndr_name" in cdf.columns:
            cal_name_col = "clndr_name"
    cal_map = {}
    if cdf is not None and cal_name_col and "clndr_id" in cdf.columns:
        cal_map = dict(zip(cdf["clndr_id"], cdf[cal_name_col]))
    if cal_id_col:
        cp_df["calendar"] = cp_df[cal_id_col].map(cal_map).fillna("")
    else:
        cp_df["calendar"] = ""

    # Build artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    critical_path_csv = out_dir / "critical_path.csv"
    cols_out = [
        resolved["TASK"]["task_id"],
        name_col if name_col else resolved["TASK"]["task_id"],
        tf_col,
        "dur_days",
        "calendar",
    ]
    cp_out = cp_df[[c for c in cols_out if c in cp_df.columns]].copy()
    # Rename columns to desired names
    rename_map = {
        resolved["TASK"]["task_id"]: "task_id",
        (name_col if name_col else resolved["TASK"]["task_id"]): "name",
        tf_col: "tf",
    }
    cp_out = cp_out.rename(columns=rename_map)
    write_csv(cp_out, critical_path_csv)
    res["artifacts"].append({"path": str(critical_path_csv), "description": "Critical path tasks"})

    # Predecessor/successor counts
    succ_col = resolved["TASKPRED"]["task_id"]
    pred_col = resolved["TASKPRED"]["pred_task_id"]
    preds_count = rdf.groupby(succ_col)[pred_col].count().rename("preds").to_dict()
    succs_count = rdf.groupby(pred_col)[succ_col].count().rename("succs").to_dict()

    cp_ids = set(cp_df[resolved["TASK"]["task_id"]].astype(str))
    gaps = []
    for tid in cp_ids:
        no_pred = preds_count.get(tid, 0) == 0
        no_succ = succs_count.get(tid, 0) == 0
        if no_pred or no_succ:
            gaps.append({"task_id": tid, "no_pred": no_pred, "no_succ": no_succ})

    missing_logic_on_cp = len(gaps)
    gaps_csv = out_dir / "critical_activity_gaps.csv"
    write_csv(pd.DataFrame(gaps), gaps_csv)
    res["artifacts"].append({"path": str(gaps_csv), "description": "Critical activities missing predecessors or successors"})

    # Summary metrics
    critical_count = int(len(cp_df))
    avg_cp_duration = float(pd.to_numeric(cp_df["dur_days"], errors="coerce").mean()) if critical_count else 0.0
    cp_cals_used = int(cp_df["calendar"].replace("", pd.NA).dropna().nunique()) if "calendar" in cp_df.columns else 0
    res["metrics"] = {
        "critical_count": critical_count,
        "avg_cp_duration_days": avg_cp_duration,
        "cp_calendars_used": cp_cals_used,
        "missing_logic_on_cp": int(missing_logic_on_cp),
    }

    # Persist summary json
    cp_summary = out_dir / "cp_summary.json"
    cp_summary.write_text(json.dumps(res["metrics"], indent=2), encoding="utf-8")
    res["artifacts"].append({"path": str(cp_summary), "description": "Critical path summary"})

    # Share CP IDs for other analyzers via extras if provided
    try:
        cp_ids_list = list(cp_ids)
        extras.setdefault("critical_task_ids", cp_ids_list)
    except Exception:
        pass

    return res


def analyze_network_integrity(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Network integrity")

    # Resolve required columns with optional pred_type
    def _resolve_np(table: str, specs: List[str]) -> Tuple[Dict[str, str], List[str]]:
        df = _df(model, table)
        mapping: Dict[str, str] = {}
        missing: List[str] = []
        if df is None:
            for s in specs:
                if not s.endswith("?"):
                    missing.append(f"{table}.{s}")
            return mapping, missing
        alias_map: Dict[str, List[str]] = {
            "task_id": ["taskid", "succ_task_id", "activity_id", "task_code"],
            "pred_task_id": ["pred_id"],
            "pred_type": ["rel_type", "relationship_type"],
        }
        def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
            want = base.lower()
            cols_lower = {c.lower(): c for c in df.columns}
            for cand in [base] + aliases:
                if cand.lower() in cols_lower:
                    return cols_lower[cand.lower()]
            for c in df.columns:
                lc = c.lower()
                if lc == want or lc.startswith(want + "_") or lc.endswith("_" + want) or lc.replace("_", "") == want:
                    return c
            return None
        for spec in specs:
            opt = spec.endswith("?")
            base = spec[:-1] if opt else spec
            col = _match(df, base, alias_map.get(base, []))
            if col:
                mapping[base] = col
            elif not opt:
                missing.append(f"{table}.{base}")
        return mapping, missing

    mapping_task, miss_t = _resolve_np("TASK", ["task_id"])
    mapping_rel, miss_r = _resolve_np("TASKPRED", ["task_id", "pred_task_id", "pred_type?"])
    missing_all = miss_t + miss_r
    if missing_all:
        res["status"] = "skipped"
        res["missing"] = missing_all
        return res

    tdf = _df(model, "TASK")
    rdf = _df(model, "TASKPRED")
    task_id_col = mapping_task["task_id"]
    succ_col = mapping_rel["task_id"]
    pred_col = mapping_rel["pred_task_id"]
    type_col = mapping_rel.get("pred_type")

    G = nx.DiGraph()
    task_ids = tdf[task_id_col].astype(str).tolist()
    G.add_nodes_from(task_ids)
    # Relationship mix
    mix_counts: Dict[str, int] = {"FS": 0, "SS": 0, "FF": 0, "SF": 0, "UNKNOWN": 0}
    code_map = {"0": "FS", "1": "SS", "2": "FF", "3": "SF", 0: "FS", 1: "SS", 2: "FF", 3: "SF"}
    for _, r in rdf.iterrows():
        u = str(r.get(pred_col, "")).strip()
        v = str(r.get(succ_col, "")).strip()
        if not u or not v:
            continue
        G.add_edge(u, v)
        rel = "UNKNOWN"
        if type_col and type_col in rdf.columns:
            val = r.get(type_col)
            if isinstance(val, str):
                key = val.strip().upper()
                rel = key if key in {"FS", "SS", "FF", "SF"} else code_map.get(key, "UNKNOWN")
            else:
                rel = code_map.get(val, "UNKNOWN")
        mix_counts[rel] = mix_counts.get(rel, 0) + 1

    # Node properties
    in_deg = G.in_degree()
    out_deg = G.out_degree()
    rows = []
    no_pred = 0
    no_succ = 0
    dangling = 0
    for n in G.nodes:
        npred = int(in_deg[n])
        nsucc = int(out_deg[n])
        f_no_pred = npred == 0
        f_no_succ = nsucc == 0
        if f_no_pred:
            no_pred += 1
        if f_no_succ:
            no_succ += 1
        if f_no_pred or f_no_succ:
            dangling += 1
        rows.append({"task_id": n, "no_pred": f_no_pred, "no_succ": f_no_succ, "dangling": f_no_pred or f_no_succ})

    ties = int(G.number_of_edges())
    activities = int(G.number_of_nodes())
    logic_density = (ties / activities) if activities else 0.0

    # Cycles detection
    cycles_list = []
    try:
        for idx, cyc in enumerate(nx.simple_cycles(G)):
            if idx >= 200:
                break
            cycles_list.append({"cycle_id": idx + 1, "sequence": " > ".join(cyc)})
    except Exception:
        pass

    # Artifacts
    ni_csv = out_dir / "network_integrity.csv"
    write_csv(pd.DataFrame(rows), ni_csv)
    res["artifacts"].append({"path": str(ni_csv), "description": "Per-activity network integrity flags"})

    mix_csv = out_dir / "relationship_mix.csv"
    mix_df = pd.DataFrame([{"type": k, "count": v} for k, v in mix_counts.items()])
    write_csv(mix_df, mix_csv)
    res["artifacts"].append({"path": str(mix_csv), "description": "Relationship mix"})

    if cycles_list:
        cyc_csv = out_dir / "network_cycles.csv"
        write_csv(pd.DataFrame(cycles_list), cyc_csv)
        res["artifacts"].append({"path": str(cyc_csv), "description": "Detected network cycles"})

    total_ss_ff = mix_counts.get("SS", 0) + mix_counts.get("FF", 0)
    total_rels = max(1, sum(mix_counts.values()) - mix_counts.get("UNKNOWN", 0))
    ss_ff_ratio = total_ss_ff / total_rels

    res["metrics"] = {
        "logic_density": round(logic_density, 3),
        "no_pred": int(no_pred),
        "no_succ": int(no_succ),
        "dangling": int(dangling),
        "ss_ff_ratio": round(ss_ff_ratio, 3),
    }
    return res


def analyze_constraint_usage(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Constraint usage")
    tdf = _df(model, "TASK")
    if tdf is None:
        res["status"] = "skipped"
        res["missing"] = ["TASK.task_id", "TASK.constraint_type?", "TASK.constraint_date?"]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    ctype_col = _match(tdf, "constraint_type", ["cnstr_type", "constrainttype"])  # optional
    cdate_col = _match(tdf, "constraint_date", ["cnstr_date", "constraintdate"])   # optional
    tf_col = _match(tdf, "total_float", ["tot_float", "total_float_hr_cnt", "totalfloat"])  # optional

    # Determine constrained rows
    is_constrained = pd.Series([False] * len(tdf))
    cols_used = []
    if ctype_col:
        cols_used.append(ctype_col)
        is_constrained = is_constrained | (tdf[ctype_col].astype(str).str.strip() != "")
    if cdate_col:
        cols_used.append(cdate_col)
        is_constrained = is_constrained | tdf[cdate_col].notna()

    constrained_df = tdf.loc[is_constrained].copy()
    total_tasks = int(len(tdf))
    constrained_count = int(len(constrained_df))
    pct_constrained = (constrained_count / total_tasks) if total_tasks else 0.0

    # Count by type
    by_type = []
    if ctype_col:
        ct = (
            constrained_df[ctype_col]
            .astype(str)
            .str.strip()
            .replace({"": "(none)"})
            .value_counts(dropna=False)
        )
        by_type = [{"constraint_type": k, "count": int(v)} for k, v in ct.items()]
    by_type_csv = out_dir / "constraints_by_type.csv"
    write_csv(pd.DataFrame(by_type), by_type_csv)
    res["artifacts"].append({"path": str(by_type_csv), "description": "Constraints grouped by type"})

    # Constraints on critical path if available
    constrained_on_cp = 0
    cp_ids = set(str(x) for x in (extras.get("critical_task_ids") or []))
    if cp_ids:
        on_cp = constrained_df[constrained_df[task_id_col].astype(str).isin(cp_ids)]
        constrained_on_cp = int(len(on_cp))
        out_cols = [task_id_col]
        if ctype_col:
            out_cols.append(ctype_col)
        if cdate_col:
            out_cols.append(cdate_col)
        if tf_col:
            out_cols.append(tf_col)
        cop_csv = out_dir / "constraints_on_cp.csv"
        df_out = on_cp[out_cols].rename(columns={task_id_col: "task_id", ctype_col or "": "constraint_type", cdate_col or "": "constraint_date", tf_col or "": "total_float"})
        write_csv(df_out, cop_csv)
        res["artifacts"].append({"path": str(cop_csv), "description": "Constrained activities on CP"})

    res["metrics"] = {
        "constrained_count": constrained_count,
        "pct_constrained": round(pct_constrained, 3),
        "constraints_on_cp": int(constrained_on_cp),
    }
    return res


def analyze_float_metrics(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Float metrics")
    tdf = _df(model, "TASK")
    if tdf is None or tdf.empty:
        res["status"] = "skipped"
        res["missing"] = ["TASK.task_id", "TASK.total_float?", "TASK.free_float?"]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    tf_col = _match(tdf, "total_float", ["tot_float", "totalfloat", "total_float_hr_cnt"])  # optional
    ff_col = _match(tdf, "free_float", ["freefloat", "free_float_hr_cnt"])  # optional

    if tf_col is None and ff_col is None:
        res["status"] = "skipped"
        res["missing"] = ["TASK.total_float", "TASK.free_float"]
        res["notes"].append("Provide at least total or free float")
        return res

    # Use total float if available, else free float for computations
    series = None
    used_col = None
    if tf_col is not None:
        series = pd.to_numeric(tdf[tf_col], errors="coerce")
        used_col = tf_col
    else:
        series = pd.to_numeric(tdf[ff_col], errors="coerce")
        used_col = ff_col

    # Metrics
    count_valid = int(series.notna().sum())
    avg_total_float = float(series.mean(skipna=True)) if count_valid else 0.0
    negatives = tdf.loc[series < 0, [task_id_col] + ([tf_col] if tf_col else []) + ([ff_col] if ff_col else [])].copy()
    if task_id_col in negatives.columns:
        negatives = negatives.rename(columns={task_id_col: "task_id", tf_col or "": "total_float", ff_col or "": "free_float"})

    # Histogram (10 bins across observed range)
    hist_csv = out_dir / "float_histogram.csv"
    if count_valid:
        s = series.dropna()
        vmin, vmax = float(s.min()), float(s.max())
        if vmin == vmax:
            bins = [vmin - 0.5, vmin + 0.5]
        else:
            step = (vmax - vmin) / 10.0
            bins = [vmin + i * step for i in range(11)]
        cat = pd.cut(s, bins=bins, include_lowest=True)
        hist = cat.value_counts().sort_index()
        hist_df = pd.DataFrame({"bin": [str(idx) for idx in hist.index], "count": hist.values})
        write_csv(hist_df, hist_csv)
        res["artifacts"].append({"path": str(hist_csv), "description": "Float histogram"})
    else:
        write_csv(pd.DataFrame(columns=["bin", "count"]), hist_csv)
        res["artifacts"].append({"path": str(hist_csv), "description": "Float histogram"})

    # Negative floats list
    neg_csv = out_dir / "negative_float.csv"
    if not negatives.empty:
        write_csv(negatives.rename(columns={task_id_col: "task_id"}), neg_csv)
    else:
        write_csv(pd.DataFrame(columns=["task_id", "total_float", "free_float"]), neg_csv)
    res["artifacts"].append({"path": str(neg_csv), "description": "Activities with negative float"})

    # Float islands: prefer grouping by WBS if available, otherwise by float buckets
    islands_csv = out_dir / "float_islands.csv"
    islands_df = pd.DataFrame()
    wbs_col = _match(tdf, "wbs_id", ["wbsid", "wbs_id_", "wbs_path"])  # optional
    if wbs_col:
        islands_df = (
            tdf.assign(_float=series)
               .groupby(wbs_col)["_float"]
               .agg(["count", "mean", "min", "max"])
               .reset_index()
               .rename(columns={wbs_col: "island_key", "count": "size", "mean": "avg_float", "min": "min_float", "max": "max_float"})
        )
    else:
        # Group by histogram bins as islands
        if count_valid:
            cat = pd.cut(series.dropna(), bins=bins, include_lowest=True)
            tmp = pd.DataFrame({"bin": cat})
            islands_df = tmp.value_counts().rename("size").reset_index().rename(columns={"bin": "island_key"})
        else:
            islands_df = pd.DataFrame(columns=["island_key", "size"])
    write_csv(islands_df, islands_csv)
    res["artifacts"].append({"path": str(islands_csv), "description": "Float islands (by WBS or bins)"})

    res["metrics"] = {
        "avg_total_float": round(avg_total_float, 3),
        "negative_count": int((series < 0).sum(skipna=True)) if count_valid else 0,
        "histogram_bins": 10 if count_valid else 0,
        "island_groups": int(len(islands_df)) if not islands_df.empty else 0,
    }
    return res


def analyze_calendar_resource_config(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Calendar & resource config")
    cdf = _df(model, "CALENDAR")
    tdf = _df(model, "TASK")
    if cdf is None or cdf.empty:
        res["status"] = "skipped"
        res["missing"] = ["CALENDAR.clndr_id", "CALENDAR.name"]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    cal_id_col = _match(cdf, "clndr_id", ["calendar_id"]) or "clndr_id"
    cal_name_col = _match(cdf, "name", ["clndr_name"]) or "name"
    work_pat_col = _match(cdf, "work_pattern", ["workpattern", "pattern"])  # optional

    # Calendar summary
    cal_map = None
    try:
        cal_map = dict(zip(cdf[cal_id_col], cdf[cal_name_col]))
    except Exception:
        cal_map = {}

    cal_counts = []
    if tdf is not None and not tdf.empty:
        task_cal_col = _match(tdf, "clndr_id", ["task_clndr_id"])  # optional
        if task_cal_col and task_cal_col in tdf.columns:
            cal_counts = (
                tdf[task_cal_col]
                .map(cal_map)
                .fillna("(unknown)")
                .value_counts()
                .rename_axis("calendar")
                .reset_index(name="count")
                .to_dict("records")
            )
    cal_sum_csv = out_dir / "calendars_summary.csv"
    write_csv(pd.DataFrame(cal_counts), cal_sum_csv)
    res["artifacts"].append({"path": str(cal_sum_csv), "description": "Calendars usage summary"})

    # Calendars used on CP
    cp_ids = set(str(x) for x in (extras.get("critical_task_ids") or []))
    cp_cal_counts = []
    if cp_ids and tdf is not None:
        task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
        task_cal_col = _match(tdf, "clndr_id", ["task_clndr_id"])  # optional
        if task_cal_col:
            sub = tdf[tdf[task_id_col].astype(str).isin(cp_ids)]
            cp_cal_counts = (
                sub[task_cal_col]
                .map(cal_map)
                .fillna("(unknown)")
                .value_counts()
                .rename_axis("calendar")
                .reset_index(name="count")
                .to_dict("records")
            )
    cp_cals_csv = out_dir / "critical_path_calendars.csv"
    write_csv(pd.DataFrame(cp_cal_counts), cp_cals_csv)
    res["artifacts"].append({"path": str(cp_cals_csv), "description": "Calendars on critical path"})

    # Non-working anomalies heuristic: multiple calendars present on CP
    cp_unique_cals = len({r.get("calendar") for r in cp_cal_counts}) if cp_cal_counts else 0

    # Leveling interference heuristic (best-effort)
    trs = _df(model, "TASKRSRC")
    leveling_suspected = 0
    if tdf is not None and trs is not None and not tdf.empty and not trs.empty:
        act_start_col = _match(tdf, "act_start", ["act_start_date", "act_start_dt"])  # optional
        early_start_col = _match(tdf, "early_start", ["early_start_date", "early_start_dt"])  # optional
        if act_start_col and early_start_col:
            try:
                starts = pd.to_datetime(tdf[act_start_col], errors="coerce") - pd.to_datetime(tdf[early_start_col], errors="coerce")
                leveling_suspected = int((starts.dt.days > 1).sum())
            except Exception:
                leveling_suspected = 0

    res["metrics"] = {
        "calendar_count": int(len(cdf)),
        "cp_unique_calendars": int(cp_unique_cals),
        "leveling_interference_suspected": int(leveling_suspected),
        "has_taskrsrc": bool(trs is not None and not trs.empty),
    }
    return res


def analyze_activity_structure(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Activity structure")
    tdf = _df(model, "TASK")
    wdf = _df(model, "PROJWBS")
    if tdf is None or tdf.empty or wdf is None or wdf.empty:
        res["status"] = "skipped"
        res["missing"] = ["TASK.task_id", "PROJWBS.wbs_id", "PROJWBS.wbs_name"]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    wbs_id_col_t = _match(tdf, "wbs_id", ["wbsid"])  # optional
    orig_col = _match(tdf, "orig_dur", ["orig_dur_hr_cnt", "original_duration", "orig_drtn_hr_cnt"])  # optional
    rem_col = _match(tdf, "remain_dur", ["remain_dur_hr_cnt", "remaining_duration", "remain_drtn_hr_cnt"])  # optional
    type_col = _match(tdf, "task_type", ["tasktype"])  # optional
    mile_col = _match(tdf, "is_milestone", ["milestone_flag", "is_milestone_flag"])  # optional

    wbs_id_col = _match(wdf, "wbs_id", ["wbsid"]) or "wbs_id"
    wbs_name_col = _match(wdf, "wbs_name", ["wbs_short_name", "wbsname"]) or "wbs_name"

    # Duration series (days or units)
    dur_series = None
    dur_col_used = None
    if rem_col and rem_col in tdf.columns:
        dur_series = pd.to_numeric(tdf[rem_col], errors="coerce")
        dur_col_used = rem_col
    elif orig_col and orig_col in tdf.columns:
        dur_series = pd.to_numeric(tdf[orig_col], errors="coerce")
        dur_col_used = orig_col

    # Duration distribution
    dist_csv = out_dir / "duration_distribution.csv"
    if dur_series is not None and dur_series.notna().any():
        s = dur_series.dropna()
        vmin, vmax = float(s.min()), float(s.max())
        if vmin == vmax:
            bins = [vmin - 0.5, vmin + 0.5]
        else:
            step = max(1.0, (vmax - vmin) / 10.0)
            bins = [vmin + i * step for i in range(11)]
        cat = pd.cut(s, bins=bins, include_lowest=True)
        hist = cat.value_counts().sort_index()
        hist_df = pd.DataFrame({"bin": [str(idx) for idx in hist.index], "count": hist.values})
        write_csv(hist_df, dist_csv)
    else:
        write_csv(pd.DataFrame(columns=["bin", "count"]), dist_csv)
    res["artifacts"].append({"path": str(dist_csv), "description": "Duration distribution"})

    # WBS activity counts
    wbs_counts_csv = out_dir / "wbs_activity_counts.csv"
    wbs_counts_df = pd.DataFrame()
    if wbs_id_col_t and wbs_id_col_t in tdf.columns:
        counts = tdf[wbs_id_col_t].value_counts().rename_axis(wbs_id_col).reset_index(name="count")
        wbs_lookup = wdf[[wbs_id_col, wbs_name_col]].drop_duplicates()
        wbs_counts_df = counts.merge(wbs_lookup, how="left", left_on=wbs_id_col, right_on=wbs_id_col)
        wbs_counts_df = wbs_counts_df[[wbs_id_col, "count", wbs_name_col]].rename(columns={wbs_id_col: "wbs_id", wbs_name_col: "wbs_name"})
    write_csv(wbs_counts_df, wbs_counts_csv)
    res["artifacts"].append({"path": str(wbs_counts_csv), "description": "WBS activity counts"})

    # Activity types
    types_csv = out_dir / "activity_types.csv"
    types_df = pd.DataFrame()
    if type_col and type_col in tdf.columns:
        vc = tdf[type_col].astype(str).str.strip().replace({"": "(none)"}).value_counts()
        types_df = vc.rename_axis("task_type").reset_index(name="count")
    write_csv(types_df, types_csv)
    res["artifacts"].append({"path": str(types_csv), "description": "Activity types summary"})

    # Metrics: long-duration list count, LOE/hammock %, milestone ratio
    long_threshold = float(thresholds.get("long_duration_days", 20)) if isinstance(thresholds, dict) else 20.0
    long_count = int((dur_series > long_threshold).sum()) if dur_series is not None else 0

    loe_ratio = 0.0
    hamm_ratio = 0.0
    milestone_ratio = 0.0
    total_tasks = int(len(tdf))
    if type_col and type_col in tdf.columns and total_tasks:
        lower = tdf[type_col].astype(str).str.lower()
        loe_ratio = float((lower.str.contains("level of effort|loe")).mean())
        hamm_ratio = float((lower.str.contains("hammock")).mean())
    if mile_col and mile_col in tdf.columns and total_tasks:
        m = tdf[mile_col]
        if m.dtype != bool:
            milestone_ratio = float((m.astype(str).str.strip().str.lower().isin(["1", "y", "true", "t"]).mean()))
        else:
            milestone_ratio = float(m.mean())

    res["metrics"] = {
        "long_duration_threshold_days": long_threshold,
        "long_duration_count": long_count,
        "loe_ratio": round(loe_ratio, 3),
        "hammock_ratio": round(hamm_ratio, 3),
        "milestone_ratio": round(milestone_ratio, 3),
    }
    return res


def analyze_schedule_settings(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Schedule settings")
    pdf = _df(model, "PROJECT")
    if pdf is None or pdf.empty:
        res["status"] = "skipped"
        res["missing"] = ["PROJECT.proj_id", "PROJECT.calc_multiple_float_paths?", "PROJECT.critical_path_method?"]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    proj_id_col = _match(pdf, "proj_id", ["project_id"]) or "proj_id"
    multi_paths_col = _match(pdf, "calc_multiple_float_paths", ["multiple_float_paths", "calc_mult_float_paths"])  # optional
    cp_method_col = _match(pdf, "critical_path_method", ["critical_path_type", "cp_method"])  # optional

    # Extract first row settings
    first = pdf.iloc[0]
    multiple_paths = None
    if multi_paths_col and multi_paths_col in pdf.columns:
        val = first.get(multi_paths_col)
        s = str(val).strip().lower()
        multiple_paths = s in {"1", "y", "true", "t"}

    cp_method = None
    if cp_method_col and cp_method_col in pdf.columns:
        cp_method = str(first.get(cp_method_col))

    settings = {
        "proj_id": str(first.get(proj_id_col)),
        "calc_multiple_float_paths": multiple_paths,
        "critical_path_method": cp_method,
    }

    # Artifact
    settings_json = out_dir / "schedule_settings.json"
    settings_json.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    res["artifacts"].append({"path": str(settings_json), "description": "Schedule settings"})

    res["metrics"] = {
        "multiple_float_paths": bool(multiple_paths) if multiple_paths is not None else False,
        "cp_method": cp_method or "",
    }
    return res


def analyze_progress_timeliness(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Progress timeliness")
    tdf = _df(model, "TASK")
    if tdf is None or tdf.empty:
        res["status"] = "skipped"
        res["missing"] = [
            "TASK.task_id",
            "TASK.phys_complete?",
            "TASK.act_start?",
            "TASK.act_end?",
            "TASK.remain_dur?",
            "TASK.status?",
        ]
        return res

    # Column resolver
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    phys_col = _match(tdf, "phys_complete", ["phys_pct_comp", "%complete", "percent_complete", "phys_complete_pct"])  # optional
    act_start_col = _match(tdf, "act_start", ["act_start_date", "act_start_dt"])  # optional
    act_end_col = _match(tdf, "act_end", ["act_end_date", "act_end_dt"])  # optional
    rem_col = _match(tdf, "remain_dur", ["remain_dur_hr_cnt", "remaining_duration"])  # optional
    status_col = _match(tdf, "status", ["task_status", "status_code"])  # optional
    bl_start_col = _match(tdf, "bl_start", ["baseline_start", "bl_start_date"])  # optional
    bl_fin_col = _match(tdf, "bl_fin", ["baseline_finish", "bl_finish", "bl_fin_date"])  # optional

    data_date = model.get("data_date")
    try:
        data_date_ts = pd.to_datetime(data_date) if data_date else None
    except Exception:
        data_date_ts = None

    # Compute planned vs actual percent
    planned_pct = pd.Series([None] * len(tdf), dtype="float64")
    if bl_start_col and bl_fin_col and data_date_ts is not None:
        bls = pd.to_datetime(tdf[bl_start_col], errors="coerce")
        blf = pd.to_datetime(tdf[bl_fin_col], errors="coerce")
        total = (blf - bls).dt.total_seconds()
        elapsed = (data_date_ts - bls).dt.total_seconds()
        frac = (elapsed / total).clip(lower=0, upper=1)
        planned_pct = frac

    def _actual_pct_row(idx: int) -> float:
        # phys_complete preferred
        if phys_col and pd.notna(tdf.at[idx, phys_col]):
            val = tdf.at[idx, phys_col]
            try:
                f = float(val)
                return f / 100.0 if f > 1.0 else f
            except Exception:
                pass
        # status and actuals
        if act_end_col and pd.notna(tdf.at[idx, act_end_col]):
            return 1.0
        if act_start_col and pd.notna(tdf.at[idx, act_start_col]):
            return 0.5
        if status_col:
            s = str(tdf.at[idx, status_col]).strip().lower()
            if s in {"completed", "complete", "done", "closed"}:
                return 1.0
            if s in {"in progress", "in-progress", "started"}:
                return 0.5
        return 0.0

    actual_pct = pd.Series([_actual_pct_row(i) for i in range(len(tdf))], dtype="float64")

    # Variances by start/finish
    start_var_days = pd.Series([None] * len(tdf), dtype="float64")
    finish_var_days = pd.Series([None] * len(tdf), dtype="float64")
    if bl_start_col:
        bls = pd.to_datetime(tdf[bl_start_col], errors="coerce")
        if act_start_col:
            acs = pd.to_datetime(tdf[act_start_col], errors="coerce")
            start_var_days = (acs - bls).dt.days
        elif data_date_ts is not None:
            # If should have started by data date but not, variance is lateness
            should_start = bls <= data_date_ts
            start_var_days = pd.Series([None] * len(tdf), dtype="float64")
            start_var_days[should_start] = (data_date_ts - bls[should_start]).dt.days
    if bl_fin_col:
        blf = pd.to_datetime(tdf[bl_fin_col], errors="coerce")
        if act_end_col:
            ace = pd.to_datetime(tdf[act_end_col], errors="coerce")
            finish_var_days = (ace - blf).dt.days
        else:
            early_fin_col = _match(tdf, "early_fin", ["early_finish", "early_finish_date", "early_fin_date"])  # optional
            if early_fin_col:
                efin = pd.to_datetime(tdf[early_fin_col], errors="coerce")
                finish_var_days = (efin - blf).dt.days
            elif data_date_ts is not None:
                should_finish = blf <= data_date_ts
                finish_var_days = pd.Series([None] * len(tdf), dtype="float64")
                finish_var_days[should_finish] = (data_date_ts - blf[should_finish]).dt.days

    # Compose output dataframe
    out = pd.DataFrame({
        "task_id": tdf[task_id_col].astype(str),
        "planned_pct": planned_pct,
        "actual_pct": actual_pct,
        "delta_pct": (actual_pct - planned_pct) if planned_pct.notna().any() else None,
        "start_var_days": start_var_days,
        "finish_var_days": finish_var_days,
    })
    pv_csv = out_dir / "progress_variances.csv"
    write_csv(out, pv_csv)
    res["artifacts"].append({"path": str(pv_csv), "description": "Planned vs actual progress and variances"})

    # On-time completion ratio
    on_time_numer = 0
    on_time_denom = 0
    if bl_fin_col and act_end_col:
        blf = pd.to_datetime(tdf[bl_fin_col], errors="coerce")
        ace = pd.to_datetime(tdf[act_end_col], errors="coerce")
        mask_completed = ace.notna()
        on_time_denom = int(mask_completed.sum())
        on_time_numer = int((ace[mask_completed] <= blf[mask_completed]).sum())
    ratio = (on_time_numer / on_time_denom) if on_time_denom else 0.0
    ot_json = out_dir / "on_time_ratio.json"
    ot_json.write_text(json.dumps({
        "on_time_completed": on_time_numer,
        "completed_total": on_time_denom,
        "ratio": ratio,
    }, indent=2), encoding="utf-8")
    res["artifacts"].append({"path": str(ot_json), "description": "On-time completion ratio"})

    res["metrics"] = {
        "avg_planned_pct": float(out["planned_pct"].mean(skipna=True)) if out["planned_pct"].notna().any() else 0.0,
        "avg_actual_pct": float(out["actual_pct"].mean(skipna=True)),
        "on_time_ratio": ratio,
    }
    return res


def analyze_baseline_comparison(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Baseline comparison")
    tdf = _df(model, "TASK")
    wdf = _df(model, "PROJWBS")
    if tdf is None or tdf.empty or wdf is None or wdf.empty:
        res["status"] = "skipped"
        res["missing"] = [
            "TASK.task_id",
            "TASK.bl_start?",
            "TASK.bl_fin?",
            "TASK.act_start?",
            "TASK.early_start?",
            "TASK.early_fin?",
            "PROJWBS.wbs_id",
            "PROJWBS.wbs_name",
        ]
        return res

    # Resolve columns
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    task_id_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    bls_col = _match(tdf, "bl_start", ["baseline_start", "bl_start_date"])  # optional
    blf_col = _match(tdf, "bl_fin", ["baseline_finish", "bl_finish", "bl_fin_date"])  # optional
    acs_col = _match(tdf, "act_start", ["act_start_date", "act_start_dt"])  # optional
    ecs_col = _match(tdf, "early_start", ["early_start_date", "early_start_dt"])  # optional
    efn_col = _match(tdf, "early_fin", ["early_finish", "early_finish_date", "early_fin_date"])  # optional
    mile_col = _match(tdf, "is_milestone", ["milestone_flag", "is_milestone_flag"])  # optional

    wbs_id_col = _match(wdf, "wbs_id", ["wbsid"]) or "wbs_id"
    wbs_name_col = _match(wdf, "wbs_name", ["wbs_short_name", "wbsname"]) or "wbs_name"

    # Variances
    out_rows = []
    if bls_col or blf_col:
        bls = pd.to_datetime(tdf[bls_col], errors="coerce") if bls_col else None
        blf = pd.to_datetime(tdf[blf_col], errors="coerce") if blf_col else None
        acs = pd.to_datetime(tdf[acs_col], errors="coerce") if acs_col else None
        ecs = pd.to_datetime(tdf[ecs_col], errors="coerce") if ecs_col else None
        efn = pd.to_datetime(tdf[efn_col], errors="coerce") if efn_col else None

        for i in range(len(tdf)):
            tid = str(tdf.at[i, task_id_col])
            start_var = None
            finish_var = None
            if bls is not None:
                if acs is not None and pd.notna(acs.iat[i]):
                    start_var = (acs.iat[i] - bls.iat[i]).days if pd.notna(bls.iat[i]) else None
                elif ecs is not None and pd.notna(ecs.iat[i]):
                    start_var = (ecs.iat[i] - bls.iat[i]).days if pd.notna(bls.iat[i]) else None
            if blf is not None:
                if efn is not None and pd.notna(efn.iat[i]):
                    finish_var = (efn.iat[i] - blf.iat[i]).days if pd.notna(blf.iat[i]) else None
            out_rows.append({
                "task_id": tid,
                "bl_start": (str(bls.iat[i]) if bls is not None else None),
                "bl_fin": (str(blf.iat[i]) if blf is not None else None),
                "act_start": (str(acs.iat[i]) if acs is not None else None),
                "early_start": (str(ecs.iat[i]) if ecs is not None else None),
                "early_fin": (str(efn.iat[i]) if efn is not None else None),
                "start_var_days": start_var,
                "finish_var_days": finish_var,
            })

    bv_csv = out_dir / "baseline_variances.csv"
    write_csv(pd.DataFrame(out_rows), bv_csv)
    res["artifacts"].append({"path": str(bv_csv), "description": "Start/finish variances vs baseline"})

    # Milestone status
    ms_rows = []
    if mile_col and blf_col:
        blf = pd.to_datetime(tdf[blf_col], errors="coerce")
        act_fin_col = _match(tdf, "act_end", ["act_end_date", "act_end_dt"])  # optional
        ace = pd.to_datetime(tdf[act_fin_col], errors="coerce") if act_fin_col else None
        for i in range(len(tdf)):
            is_ms = False
            try:
                val = tdf.at[i, mile_col]
                is_ms = bool(val) if isinstance(val, bool) else str(val).strip().lower() in {"1", "y", "true", "t"}
            except Exception:
                is_ms = False
            if not is_ms:
                continue
            status = "unknown"
            if ace is not None and pd.notna(ace.iat[i]) and pd.notna(blf.iat[i]):
                status = "on_time" if ace.iat[i] <= blf.iat[i] else "late"
            elif pd.notna(blf.iat[i]):
                status = "pending"
            ms_rows.append({
                "task_id": str(tdf.at[i, task_id_col]),
                "baseline_finish": str(blf.iat[i]) if pd.notna(blf.iat[i]) else None,
                "actual_finish": str(ace.iat[i]) if ace is not None and pd.notna(ace.iat[i]) else None,
                "status": status,
            })
    ms_csv = out_dir / "milestone_status.csv"
    write_csv(pd.DataFrame(ms_rows), ms_csv)
    res["artifacts"].append({"path": str(ms_csv), "description": "Milestone status vs baseline"})

    # Metrics: slipped activities count (>0 finish_var_days)
    slipped = 0
    try:
        df_bv = pd.DataFrame(out_rows)
        slipped = int((pd.to_numeric(df_bv["finish_var_days"], errors="coerce") > 0).sum())
    except Exception:
        slipped = 0

    # CP deltas vs baseline (best-effort): tasks on CP today intersect with baseline tasks set (if provided)
    cp_current = set(str(x) for x in (extras.get("critical_task_ids") or []))
    cp_baseline = set(str(x) for x in (extras.get("baseline_critical_task_ids") or []))
    cp_deltas = len((cp_current - cp_baseline) | (cp_baseline - cp_current)) if cp_current or cp_baseline else 0

    res["metrics"] = {
        "slipped_activities": slipped,
        "cp_deltas": int(cp_deltas),
    }
    return res


def analyze_cp_volatility(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("CP volatility")

    # Helper to compute CP IDs from a model
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    def _cp_ids_from_model(m: Dict[str, Any]) -> List[str]:
        tdf = _df(m, "TASK")
        if tdf is None or tdf.empty:
            return []
        lp_col = _match(tdf, "longest_path_flag", ["longest_flag"])  # optional
        tf_col = _match(tdf, "total_float", ["tot_float", "totalfloat", "total_float_hr_cnt"])  # optional
        tid_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
        if lp_col and lp_col in tdf.columns:
            flags = tdf[lp_col].astype(str).str.strip().str.lower().isin(["1", "y", "true", "t"])  # type: ignore[call-arg]
            return tdf.loc[flags, tid_col].astype(str).tolist()
        if tf_col and tf_col in tdf.columns:
            tf = pd.to_numeric(tdf[tf_col], errors="coerce")
            return tdf.loc[tf <= 0, tid_col].astype(str).tolist()
        return []

    prior_model = (extras or {}).get("prior_model")
    if not isinstance(prior_model, dict):
        res["status"] = "skipped"
        res["notes"].append("Provide prior .xer snapshot to compute CP volatility.")
        return res

    current_cp = set(str(x) for x in (extras.get("critical_task_ids") or _cp_ids_from_model(model)))
    prior_cp = set(str(x) for x in _cp_ids_from_model(prior_model))

    joined = sorted(current_cp - prior_cp)
    left = sorted(prior_cp - current_cp)
    membership_changes = len(joined) + len(left)

    # Float variance delta (mean change and negative count change)
    def _float_stats(m: Dict[str, Any]) -> Tuple[float, int]:
        tdf = _df(m, "TASK")
        if tdf is None or tdf.empty:
            return 0.0, 0
        tf_col = _match(tdf, "total_float", ["tot_float", "totalfloat", "total_float_hr_cnt"])  # optional
        if not tf_col:
            return 0.0, 0
        s = pd.to_numeric(tdf[tf_col], errors="coerce")
        mean = float(s.mean(skipna=True)) if s.notna().any() else 0.0
        neg = int((s < 0).sum(skipna=True)) if s.notna().any() else 0
        return mean, neg

    cur_mean, cur_neg = _float_stats(model)
    prior_mean, prior_neg = _float_stats(prior_model)

    vol_metrics = {
        "joined_cp": len(joined),
        "left_cp": len(left),
        "cp_changes_count": membership_changes,
        "avg_total_float_delta": round(cur_mean - prior_mean, 3),
        "negative_float_delta": int(cur_neg - prior_neg),
    }

    # Artifacts
    diff_csv = out_dir / "cp_membership_diff.csv"
    rows = ([{"task_id": tid, "change": "joined"} for tid in joined] +
            [{"task_id": tid, "change": "left"} for tid in left])
    write_csv(pd.DataFrame(rows), diff_csv)
    res["artifacts"].append({"path": str(diff_csv), "description": "Critical path membership changes"})

    vol_json = out_dir / "cp_volatility.json"
    vol_json.write_text(json.dumps(vol_metrics, indent=2), encoding="utf-8")
    res["artifacts"].append({"path": str(vol_json), "description": "Critical path volatility summary"})

    res["metrics"] = vol_metrics
    return res


def analyze_float_risk_trends(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Float risk trends")
    history = (extras or {}).get("history")
    if not isinstance(history, list) or not history:
        res["status"] = "skipped"
        res["notes"].append("Supply monthly snapshots to compute trends.")
        return res

    # Helper
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    # Collect time series
    rows = []
    for m in history:
        if not isinstance(m, dict):
            continue
        date = m.get("data_date")
        try:
            ts = pd.to_datetime(date)
        except Exception:
            ts = pd.NaT
        tdf = _df(m, "TASK")
        if tdf is None or tdf.empty:
            rows.append({"date": ts, "avg_total_float": None, "pct_negative": None, "near_crit_pct": None})
            continue
        tf_col = _match(tdf, "total_float", ["tot_float", "totalfloat", "total_float_hr_cnt"])  # optional
        if not tf_col:
            rows.append({"date": ts, "avg_total_float": None, "pct_negative": None, "near_crit_pct": None})
            continue
        s = pd.to_numeric(tdf[tf_col], errors="coerce")
        valid = s.notna()
        if not valid.any():
            rows.append({"date": ts, "avg_total_float": None, "pct_negative": None, "near_crit_pct": None})
            continue
        avg_tf = float(s.mean(skipna=True))
        pct_neg = float((s < 0).mean())
        threshold = float(thresholds.get("near_critical_threshold_days", 5)) if isinstance(thresholds, dict) else 5.0
        near_crit = float((s <= threshold).mean())
        rows.append({"date": ts, "avg_total_float": avg_tf, "pct_negative": pct_neg, "near_crit_pct": near_crit})

    trend_df = pd.DataFrame(rows).sort_values("date")
    # Compute slopes using simple least squares against days since first
    slope_avg = 0.0
    slope_near = 0.0
    if trend_df["date"].notna().sum() >= 2:
        dates = trend_df["date"].dropna()
        x = (dates - dates.iloc[0]).dt.days.astype(float)
        def _slope(y: pd.Series) -> float:
            yv = y.loc[dates.index].astype(float)
            xm = float(x.mean())
            ym = float(yv.mean())
            num = float(((x - xm) * (yv - ym)).sum())
            den = float(((x - xm) ** 2).sum())
            return (num / den) if den != 0 else 0.0
        slope_avg = _slope(trend_df["avg_total_float"])
        slope_near = _slope(trend_df["near_crit_pct"])

    # Artifacts
    trends_csv = out_dir / "float_trends.csv"
    write_csv(trend_df, trends_csv)
    res["artifacts"].append({"path": str(trends_csv), "description": "Float risk trends over time"})

    comp_idx = {
        "near_critical_threshold_days": float(thresholds.get("near_critical_threshold_days", 5)) if isinstance(thresholds, dict) else 5.0,
        "slope_avg_total_float_per_day": slope_avg,
        "slope_near_critical_pct_per_day": slope_near,
        "latest_near_critical_pct": float(trend_df["near_crit_pct"].dropna().iloc[-1]) if trend_df["near_crit_pct"].notna().any() else None,
    }
    comp_json = out_dir / "compression_index.json"
    comp_json.write_text(json.dumps(comp_idx, indent=2), encoding="utf-8")
    res["artifacts"].append({"path": str(comp_json), "description": "Compression index"})

    res["metrics"] = {
        "float_consumption_rate": slope_avg,
        "near_critical_trend": slope_near,
    }
    return res


def analyze_sensitivity_index(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Sensitivity index")

    # Resolve inputs
    def _match(df: pd.DataFrame, base: str, aliases: List[str]) -> Optional[str]:
        cols_lower = {c.lower(): c for c in df.columns}
        for cand in [base] + aliases:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        for c in df.columns:
            lc = c.lower()
            if lc == base.lower() or lc.startswith(base.lower() + "_") or lc.endswith("_" + base.lower()) or lc.replace("_", "") == base.lower():
                return c
        return None

    tdf = _df(model, "TASK")
    rdf = _df(model, "TASKPRED")
    if tdf is None or rdf is None or tdf.empty or rdf.empty:
        res["status"] = "skipped"
        res["missing"] = ["TASK.task_id", "TASK.total_float?", "TASK.driving_path_flag?", "TASKPRED.task_id", "TASKPRED.pred_task_id"]
        return res

    tid_col = _match(tdf, "task_id", ["taskid", "activity_id", "task_code"]) or "task_id"
    tf_col = _match(tdf, "total_float", ["tot_float", "totalfloat", "total_float_hr_cnt"])  # optional
    drive_col = _match(tdf, "driving_path_flag", ["driving", "is_driving"])  # optional
    succ_col = _match(rdf, "task_id", ["succ_task_id"]) or "task_id"
    pred_col = _match(rdf, "pred_task_id", ["pred_id"]) or "pred_task_id"

    # Build graph
    G = nx.DiGraph()
    task_ids = tdf[tid_col].astype(str).tolist()
    G.add_nodes_from(task_ids)
    for _, r in rdf.iterrows():
        u = str(r.get(pred_col, "")).strip()
        v = str(r.get(succ_col, "")).strip()
        if not u or not v:
            continue
        G.add_edge(u, v)

    # Compute downstream path length approximation (limited depth to avoid cycles)
    def _downstream_depth(node: str, max_depth: int = 2000) -> int:
        visited = set([node])
        frontier = [node]
        depth = 0
        while frontier and depth < max_depth:
            next_frontier = []
            for n in frontier:
                for succ in G.successors(n):
                    if succ not in visited:
                        visited.add(succ)
                        next_frontier.append(succ)
            if not next_frontier:
                break
            frontier = next_frontier
            depth += 1
        return depth

    threshold_days = float(thresholds.get("near_critical_threshold_days", 5)) if isinstance(thresholds, dict) else 5.0
    ssi_rows = []
    near_paths_rows = []
    tf_series = pd.to_numeric(tdf[tf_col], errors="coerce") if tf_col else pd.Series([None] * len(tdf))
    drive_flags = None
    if drive_col and drive_col in tdf.columns:
        drive_flags = tdf[drive_col].astype(str).str.strip().str.lower().isin(["1", "y", "true", "t"])  # type: ignore[call-arg]

    for i in range(len(tdf)):
        tid = str(tdf.at[i, tid_col])
        tf_val = None
        try:
            tf_val = float(tf_series.iat[i]) if tf_col else None
        except Exception:
            tf_val = None
        near_critical = False
        if tf_val is not None:
            near_critical = tf_val <= threshold_days
        if drive_flags is not None and bool(drive_flags.iat[i]):
            near_critical = True

        dlen = _downstream_depth(tid)
        proximity = 0.0
        if tf_val is not None:
            proximity = max(0.0, min(1.0, (threshold_days - tf_val) / threshold_days))
        score = (1.0 if near_critical else 0.25) * (1.0 + (dlen ** 0.5)) * (1.0 + proximity)
        ssi_rows.append({"task_id": tid, "score": round(float(score), 3), "tf": tf_val, "near_critical": bool(near_critical), "downstream_len": int(dlen)})
        if near_critical:
            for succ in G.successors(tid):
                near_paths_rows.append({"from": tid, "to": succ})

    ssi_csv = out_dir / "sensitivity_index.csv"
    write_csv(pd.DataFrame(ssi_rows), ssi_csv)
    res["artifacts"].append({"path": str(ssi_csv), "description": "Approximate schedule sensitivity index"})

    near_csv = out_dir / "near_critical_paths.csv"
    write_csv(pd.DataFrame(near_paths_rows), near_csv)
    res["artifacts"].append({"path": str(near_csv), "description": "Near-critical path segments"})

    # Metrics: top-10 avg score and count of near-critical
    df_ssi = pd.DataFrame(ssi_rows)
    top10 = float(df_ssi.sort_values("score", ascending=False)["score"].head(10).mean()) if not df_ssi.empty else 0.0
    near_count = int(df_ssi["near_critical"].sum()) if not df_ssi.empty else 0
    res["metrics"] = {"avg_top10_ssi": round(top10, 3), "near_critical_count": near_count}
    return res


def analyze_fast_track_parallelism(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Fast-track parallelism")
    res["status"] = "ok"
    res["notes"].append("Placeholder")
    return res


def analyze_resource_efficiency(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Resource efficiency")
    has_taskrsrc = _df(model, "TASKRSRC") is not None
    res["metrics"] = {"has_taskrsrc": has_taskrsrc}
    return res


def analyze_trade_productivity_trends(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Trade productivity trends")
    res["status"] = "skipped"
    res["notes"].append("Requires quantities/units; not provided")
    return res


def analyze_schedule_usability(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Schedule usability")
    tdf = _df(model, "TASK")
    res["metrics"] = {"has_task_table": bool(tdf is not None)}
    return res


def analyze_update_quality(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Update quality")
    tdf = _df(model, "TASK")
    if tdf is None:
        res["status"] = "skipped"
        res["missing"] = ["TASK"]
        return res
    progress_cols = [c for c in tdf.columns if any(k in c.lower() for k in ["act", "%", "complete", "update"]) ]
    res["metrics"] = {"progress_columns": progress_cols}
    return res


def analyze_field_variance_reliability(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Field variance reliability")
    res["status"] = "skipped"
    res["notes"].append("Requires look-ahead/logs; not provided")
    return res


def analyze_program_health(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Program health")
    res["status"] = "skipped"
    res["notes"].append("Multi-project not provided")
    return res


def analyze_exec_indicators(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    res = _base_result("Executive indicators")
    res["status"] = "ok"
    res["metrics"] = {"has_data_date": bool(model.get("data_date") is not None)}
    return res


# Registry (order matters)
ANALYZERS: List[Callable[[Dict[str, Any], Path, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = [
    analyze_critical_path_integrity,
    analyze_network_integrity,
    analyze_constraint_usage,
    analyze_float_metrics,
    analyze_calendar_resource_config,
    analyze_activity_structure,
    analyze_schedule_settings,
    analyze_progress_timeliness,
    analyze_baseline_comparison,
    analyze_cp_volatility,
    analyze_float_risk_trends,
    analyze_sensitivity_index,
    analyze_fast_track_parallelism,
    analyze_resource_efficiency,
    analyze_trade_productivity_trends,
    analyze_schedule_usability,
    analyze_update_quality,
    analyze_field_variance_reliability,
    analyze_program_health,
    analyze_exec_indicators,
]


def _score_from_result(result: Dict[str, Any]) -> int:
    status = result.get("status")
    if status == "skipped":
        return 0
    missing = result.get("missing", []) or []
    base = 100
    penalty = min(100, 10 * len(missing))
    return max(0, base - penalty)


def run_all(model: Dict[str, Any], out_dir: Path, thresholds: Dict[str, Any], extras: Dict[str, Any]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subscores: Dict[str, int] = {}
    missing_requirements: Dict[str, List[str]] = {}

    results: List[Dict[str, Any]] = []
    for analyzer in ANALYZERS:
        name = analyzer.__name__
        try:
            result = analyzer(model, out_dir, thresholds or {}, extras or {})
            category = result.get("category", name)
            results.append(result)
            subscores[category] = _score_from_result(result)
            if result.get("missing"):
                missing_requirements[category] = list(result.get("missing") or [])
        except Exception as exc:
            # Record skipped result
            category = name
            result = _base_result(category)
            result["status"] = "skipped"
            result["notes"].append(f"Exception: {exc}")
            results.append(result)
            subscores[category] = 0
            missing_requirements[category] = []
            # Write small error file
            err = {
                "analyzer": name,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            }
            err_path = out_dir / f"{name}_error.json"
            err_path.write_text(json.dumps(err, indent=2), encoding="utf-8")

    score = int(round(sum(subscores.values()) / max(1, len(subscores))))
    health = {
        "score": score,
        "subscores": subscores,
        "missing_requirements": missing_requirements,
        "results": results,
    }
    # Persist overall health
    (out_dir / "schedule_health.json").write_text(json.dumps(health, indent=2), encoding="utf-8")
    return health


