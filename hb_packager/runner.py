from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from .crosswalk import build_master
from .normalize_budget_pdf import normalize_budget_pdf
from .normalize_forecast import normalize_forecast
from .normalize_jchr_pdf import normalize_jchr_pdf
from .normalize_xer import normalize_xer
from .normalize_change_events import normalize_change_events
from .synonyms import load_all_knowledge
from .writer import Manifest, write_outputs
from .header_repair import extract_clean_cost_code


def _categorize_inputs(input_paths: List[str]) -> Dict[str, List[str]]:
    out = {"forecast": [], "budget_pdf": [], "jchr_pdf": [], "xer": [], "others": []}
    for p in input_paths:
        ext = Path(p).suffix.lower()
        if ext in {".csv", ".xlsx", ".xls"}:
            out["forecast"].append(str(Path(p).resolve()))
        elif ext == ".pdf":
            name = Path(p).name.lower()
            if "jchr" in name or "cost history" in name or "job cost" in name:
                out["jchr_pdf"].append(str(Path(p).resolve()))
            else:
                out["budget_pdf"].append(str(Path(p).resolve()))
        elif ext == ".xer":
            out["xer"].append(str(Path(p).resolve()))
        else:
            out["others"].append(str(Path(p).resolve()))
    return out


def run_packager(
    input_paths: List[str],
    knowledge_dir: str,
    out_dir: str,
    project_id: str | None,
    period: str | None,
    print_maps: bool = False,  # unused; runner does not print
    dry_run: bool = False,     # if True, skip EVA/XER parsing
) -> Dict[str, Any]:
    start_ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir_path = Path(out_dir).resolve()
    out_dir_path.mkdir(parents=True, exist_ok=True)

    discovered = _categorize_inputs(input_paths)
    knowledge = load_all_knowledge(knowledge_dir)
    warnings: List[str] = []

    # Forecasts
    forecast_frames: List[pd.DataFrame] = []
    header_maps: Dict[str, Dict[str, Any]] = {}
    coverage_per_file: Dict[str, float] = {}
    for fpath in discovered.get("forecast", []):
        p = Path(fpath)
        if p.suffix.lower() in {".xlsx", ".xls"}:
            try:
                xl = pd.ExcelFile(p)
                for sheet in xl.sheet_names:
                    try:
                        tmp_df = pd.read_excel(xl, sheet_name=sheet)
                        tmp_csv = out_dir_path / f"_tmp_sheet_{p.stem}_{sheet}.csv"
                        tmp_df.to_csv(tmp_csv, index=False)
                        df_i, rep = normalize_forecast(str(tmp_csv), knowledge)
                        forecast_frames.append(df_i)
                        header_maps[f"{p.name}::{sheet}"] = rep.get("header_map", {})
                        # compute coverage counts
                        total = len(df_i)
                        have = int(df_i["cost_code"].notna().sum()) if "cost_code" in df_i.columns else 0
                        pct = round((have/total)*100.0, 2) if total else 0.0
                        coverage_per_file[f"{p.name}::{sheet}"] = {"rows_with_code": have, "total_rows": total, "percent": pct}
                    except Exception as exc:
                        warnings.append(f"forecast sheet failed {p.name}::{sheet}: {exc}")
            except Exception as exc:
                warnings.append(f"failed to open excel {p.name}: {exc}")
        else:
            try:
                df_i, rep = normalize_forecast(str(p), knowledge)
                forecast_frames.append(df_i)
                header_maps[p.name] = rep.get("header_map", {})
                total = len(df_i)
                have = int(df_i["cost_code"].notna().sum()) if "cost_code" in df_i.columns else 0
                pct = round((have/total)*100.0, 2) if total else 0.0
                coverage_per_file[p.name] = {"rows_with_code": have, "total_rows": total, "percent": pct}
            except Exception as exc:
                warnings.append(f"failed to normalize forecast {p.name}: {exc}")
    forecast_df = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame(columns=["cost_code","description"]) 

    # Budget PDFs
    budget_frames: List[pd.DataFrame] = []
    budget_cov: Dict[str, dict] = {}
    for bpath in discovered.get("budget_pdf", []):
        p = Path(bpath)
        try:
            df_i, rep = normalize_budget_pdf(str(p), knowledge)
            budget_frames.append(df_i)
            if rep.get("header_map"):
                header_maps[p.name] = rep.get("header_map")
            # coverage based on budget_code if present
            total = len(df_i)
            have = int(df_i["budget_code"].notna().sum()) if "budget_code" in df_i.columns else 0
            pct = round((have/total)*100.0, 2) if total else 0.0
            budget_cov[p.name] = {"rows_with_code": have, "total_rows": total, "percent": pct}
        except Exception as exc:
            warnings.append(f"failed to normalize budget pdf {p.name}: {exc}")
    budget_df = pd.concat(budget_frames, ignore_index=True) if budget_frames else pd.DataFrame(columns=["budget_code","description"]) 

    # JCHR PDFs
    jchr_frames: List[pd.DataFrame] = []
    jchr_cov: Dict[str, dict] = {}
    for jpath in discovered.get("jchr_pdf", []):
        p = Path(jpath)
        try:
            df_i, rep = normalize_jchr_pdf(str(p), knowledge)
            jchr_frames.append(df_i)
            total = len(df_i)
            keycol = "division_or_code" if "division_or_code" in df_i.columns else ("cost_code" if "cost_code" in df_i.columns else None)
            have = int(df_i[keycol].notna().sum()) if keycol else 0
            pct = round((have/total)*100.0, 2) if total else 0.0
            jchr_cov[p.name] = {"rows_with_code": have, "total_rows": total, "percent": pct}
        except Exception as exc:
            warnings.append(f"failed to normalize jchr pdf {p.name}: {exc}")
    jchr_df = pd.concat(jchr_frames, ignore_index=True) if jchr_frames else pd.DataFrame(columns=["division_or_code","category"]) 

    # Optional XER (skip if dry_run)
    if not dry_run:
        for xpath in discovered.get("xer", []):
            p = Path(xpath)
            try:
                _, rep = normalize_xer(str(p))
                if rep.get("warnings"):
                    warnings.extend([f"xer {p.name}: {w}" for w in rep["warnings"]])
            except Exception as exc:
                warnings.append(f"failed to parse xer {p.name}: {exc}")

    # Change Events discovery (Procore CSVs)
    ce_files: List[str] = []
    for pth in input_paths:
        pp = Path(pth)
        if pp.suffix.lower() == ".csv":
            name_l = pp.name.lower()
            if ("changeevent" in name_l) or ("change event" in name_l):
                ce_files.append(str(pp.resolve()))
            else:
                # Peek at headers to detect Event # and Cost Code
                try:
                    import csv
                    with open(pp, "r", encoding="utf-8", errors="ignore") as f:
                        reader = csv.reader(f)
                        headers = next(reader, [])
                    heads = [h.strip().lower() for h in headers]
                    if ("event #" in heads or "event#" in heads or "event id" in heads) and ("cost code" in heads or "cost_code" in heads):
                        ce_files.append(str(pp.resolve()))
                except Exception:
                    pass

    ce_norm_frames: List[pd.DataFrame] = []
    ce_owner_frames: List[pd.DataFrame] = []
    ce_cost_frames: List[pd.DataFrame] = []
    ce_manifest: Dict[str, Any] = {"files": [], "row_count": 0, "columns": [], "warnings": []}
    for ce in ce_files:
        try:
            df_norm, roll_owner, roll_cost, rep = normalize_change_events(ce, knowledge)
            ce_norm_frames.append(df_norm)
            if not roll_owner.empty:
                ce_owner_frames.append(roll_owner.rename(columns={"amount": "pending_owner_exposure_ce"}))
            if not roll_cost.empty:
                ce_cost_frames.append(roll_cost.rename(columns={"amount": "pending_cost_exposure_ce"}))
            ce_manifest["files"].append(ce)
            ce_manifest["row_count"] += int(df_norm.shape[0])
            if not ce_manifest["columns"] and list(df_norm.columns):
                ce_manifest["columns"] = list(df_norm.columns)
            ce_manifest["warnings"].extend(rep.get("warnings", []))
        except Exception as exc:
            warnings.append(f"failed to normalize change events {Path(ce).name}: {exc}")


    # Build master
    master_df, cross_report = build_master(forecast_df, budget_df, jchr_df, knowledge)

    # Merge CE exposure into master
    if ce_owner_frames or ce_cost_frames:
        ce_owner = pd.concat(ce_owner_frames, ignore_index=True) if ce_owner_frames else pd.DataFrame(columns=["cost_code","pending_owner_exposure_ce"])
        ce_cost = pd.concat(ce_cost_frames, ignore_index=True) if ce_cost_frames else pd.DataFrame(columns=["cost_code","pending_cost_exposure_ce"])
        if not ce_owner.empty:
            master_df = master_df.merge(ce_owner, on="cost_code", how="outer")
        if not ce_cost.empty:
            master_df = master_df.merge(ce_cost, on="cost_code", how="outer")

    # Compute unmapped only lists (codes present in one source but not others)
    def _codes_from_forecast(df: pd.DataFrame) -> set:
        if df is None or df.empty or "cost_code" not in df.columns:
            return set()
        return set(df["cost_code"].dropna().astype(str))

    def _codes_from_budget(df: pd.DataFrame) -> set:
        if df is None or df.empty:
            return set()
        if "cost_code" in df.columns:
            return set(df["cost_code"].dropna().astype(str))
        if "budget_code" in df.columns:
            return set(df["budget_code"].dropna().astype(str).map(lambda s: extract_clean_cost_code(s) or s))
        return set()

    def _codes_from_jchr(df: pd.DataFrame) -> set:
        if df is None or df.empty:
            return set()
        for col in ("cost_code", "division_or_code"):
            if col in df.columns:
                return set(df[col].dropna().astype(str).map(lambda s: extract_clean_cost_code(s) or s))
        return set()

    f_set = _codes_from_forecast(forecast_df)
    b_set = _codes_from_budget(budget_df)
    j_set = _codes_from_jchr(jchr_df)
    unmapped = {
        "forecast_only": sorted(list(f_set - b_set - j_set)),
        "budget_only": sorted(list(b_set - f_set - j_set)),
        "jchr_only": sorted(list(j_set - f_set - b_set)),
    }

    end_ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = Manifest(
        project_id=project_id,
        period=period,
        run_started_at=start_ts,
        run_finished_at=end_ts,
        version=__import__("hb_packager").__version__,
        inputs_discovered=discovered,
        knowledge_loaded=list(knowledge.get("loaded_files", [])) if isinstance(knowledge, dict) else [],
        warnings=warnings,
        files_seen=discovered,
        header_maps=header_maps,
        coverage={"forecasts": coverage_per_file, "crosswalk": cross_report.get("coverage_percent", {})},
    )

    # Compute exposure totals if CE columns exist
    exp_totals = {}
    for col in ("pending_owner_exposure_ce", "pending_cost_exposure_ce"):
        if col in master_df.columns:
            try:
                exp_totals[col] = float(master_df[col].fillna(0).sum())
            except Exception:
                exp_totals[col] = 0.0
    if exp_totals:
        manifest.exposure_totals = exp_totals

    out_paths = write_outputs(out_dir_path, forecast_df, budget_df, jchr_df, master_df, manifest, logger=None)

    # Write change events outputs if present
    if ce_norm_frames:
        ce_norm = pd.concat(ce_norm_frames, ignore_index=True)
        ce_owner_all = pd.concat(ce_owner_frames, ignore_index=True) if ce_owner_frames else pd.DataFrame(columns=["cost_code","pending_owner_exposure_ce"])
        ce_cost_all = pd.concat(ce_cost_frames, ignore_index=True) if ce_cost_frames else pd.DataFrame(columns=["cost_code","pending_cost_exposure_ce"])
        ce_norm_path = (out_dir_path / "change_events_normalized.csv").resolve()
        ce_owner_path = (out_dir_path / "change_events_owner_exposure_by_cost_code.csv").resolve()
        ce_cost_path  = (out_dir_path / "change_events_cost_exposure_by_cost_code.csv").resolve()
        ce_norm.to_csv(ce_norm_path, index=False)
        ce_owner_all.to_csv(ce_owner_path, index=False)
        ce_cost_all.to_csv(ce_cost_path, index=False)
        out_paths["change_events_normalized"] = str(ce_norm_path)
        out_paths["change_events_owner_exposure"] = str(ce_owner_path)
        out_paths["change_events_cost_exposure"] = str(ce_cost_path)

        # add to manifest
        if isinstance(manifest, Manifest):
            # Manifest is a dataclass; we can't add fields directly to asdict output, so just tack onto return structure
            pass

    # Transform header_maps to arrays of rows as requested
    header_maps_rows: Dict[str, List[dict]] = {}
    for fname, mapping in header_maps.items():
        rows = []
        if isinstance(mapping, dict):
            for raw, meta in mapping.items():
                rows.append({
                    "raw": raw,
                    "canonical": meta.get("canonical"),
                    "score": meta.get("score"),
                    "source": meta.get("source"),
                })
        header_maps_rows[fname] = rows

    # Build coverage object merging forecasts,budgets,jchr
    coverage: Dict[str, dict] = {}
    for k, v in coverage_per_file.items():
        coverage[k] = v
    for k, v in budget_cov.items():
        coverage[k] = v
    for k, v in jchr_cov.items():
        coverage[k] = v

    outputs_map = {
        "forecast": out_paths.get("forecast_normalized_csv", ""),
        "budget": out_paths.get("budget_normalized_csv", ""),
        "jchr": out_paths.get("jchr_normalized_csv", ""),
        "master": out_paths.get("master_cost_codes_csv", ""),
        "manifest": out_paths.get("manifest_json", ""),
    }

    return {
        "knowledge_loaded": manifest.knowledge_loaded,
        "files_seen": manifest.inputs_discovered,
        "header_maps": header_maps_rows,
        "coverage": coverage,
        "unmapped": unmapped,
        "change_events": ce_manifest,
        "warnings": warnings,
        "outputs": outputs_map,
    }


