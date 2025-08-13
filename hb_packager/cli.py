from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import __version__
from .io_discovery import discover_inputs
from .utils import configure_logging, ensure_directory


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hb-packager",
        description=(
            "Normalize construction Forecast, Budget (PDF), and JCHR (PDF) into a master cost code crosswalk."
        ),
    )
    parser.add_argument("--in", dest="input_dir", required=True, help="Input directory to scan")
    parser.add_argument("--out", dest="out_dir", required=True, help="Output directory")
    parser.add_argument("--knowledge", dest="knowledge_dir", required=False, help="Knowledge directory (YAML)")
    parser.add_argument("--project-id", dest="project_id", required=False, help="Optional project identifier")
    parser.add_argument("--period", dest="period", required=False, help="Optional period (e.g., 2025-07)")
    parser.add_argument("--print-maps", dest="print_maps", action="store_true", help="Print header maps and coverage after run")
    parser.add_argument("--version", action="version", version=f"hb-packager {__version__}")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    # Defer heavy imports until after arg parsing so `-h` works without deps installed
    import pandas as pd  # type: ignore
    from .crosswalk import build_master  # type: ignore
    from .normalize_budget_pdf import normalize_budget_pdf  # type: ignore
    from .normalize_forecast import normalize_forecast, normalize_forecast_file  # type: ignore
    from .normalize_jchr_pdf import normalize_jchr_pdf  # type: ignore
    from .normalize_xer import normalize_xer  # type: ignore
    from .synonyms import load_all_knowledge  # type: ignore
    from .writer import Manifest, write_outputs  # type: ignore

    out_dir = Path(args.out_dir)
    ensure_directory(out_dir)
    logger = configure_logging(out_dir / "log.txt")

    logger.info("hb-packager %s", __version__)
    start_ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    discovered = discover_inputs(args.input_dir)
    logger.info("Discovered inputs: %s", {k: len(v) for k, v in discovered.items()})

    knowledge = load_all_knowledge(args.knowledge_dir)
    warnings: list[str] = []

    # Normalize Forecasts (CSV/XLSX) - handle multi-sheet for XLSX
    forecast_frames: list[pd.DataFrame] = []
    header_maps: dict[str, dict] = {}
    coverage_per_file: dict[str, float] = {}
    for fpath in discovered.get("forecast", []):
        p = Path(fpath)
        if p.suffix.lower() in {".xlsx", ".xls"}:
            try:
                import pandas as _pd
                xl = _pd.ExcelFile(p)
                for sheet in xl.sheet_names:
                    try:
                        # Write out to temp CSV to reuse normalize_forecast(path)
                        tmp_csv = out_dir / f"_tmp_sheet_{p.stem}_{sheet}.csv"
                        _pd.read_excel(xl, sheet_name=sheet).to_csv(tmp_csv, index=False)
                        df_i, rep = normalize_forecast(str(tmp_csv), knowledge)
                        forecast_frames.append(df_i)
                        header_maps[f"{p.name}::{sheet}"] = rep.get("header_map", {})
                        coverage_per_file[f"{p.name}::{sheet}"] = rep.get("coverage_percent", 0.0)
                    except Exception as exc:
                        warnings.append(f"forecast sheet failed {p.name}::{sheet}: {exc}")
            except Exception as exc:
                warnings.append(f"failed to open excel {p.name}: {exc}")
        else:
            try:
                df_i, rep = normalize_forecast(str(p), knowledge)
                forecast_frames.append(df_i)
                header_maps[p.name] = rep.get("header_map", {})
                coverage_per_file[p.name] = rep.get("coverage_percent", 0.0)
            except Exception as exc:
                warnings.append(f"failed to normalize forecast {p.name}: {exc}")
                logger.exception("Failed forecast normalization")
    forecast_df = pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame(columns=["cost_code","description"]) 
    logger.info("Normalized forecast rows: %d", len(forecast_df))

    # Normalize Budget PDFs
    budget_frames: list[pd.DataFrame] = []
    for bpath in discovered.get("budget_pdf", []):
        p = Path(bpath)
        try:
            df_i, rep = normalize_budget_pdf(str(p), knowledge)
            budget_frames.append(df_i)
            if rep.get("header_map"):
                header_maps[p.name] = rep.get("header_map")
        except Exception as exc:
            warnings.append(f"failed to normalize budget pdf {p.name}: {exc}")
            logger.exception("Failed budget normalization")
    budget_df = pd.concat(budget_frames, ignore_index=True) if budget_frames else pd.DataFrame(columns=["budget_code","description"]) 
    logger.info("Normalized budget rows: %d", len(budget_df))

    # Normalize JCHR PDFs
    jchr_frames: list[pd.DataFrame] = []
    for jpath in discovered.get("jchr_pdf", []):
        p = Path(jpath)
        try:
            df_i, rep = normalize_jchr_pdf(str(p), knowledge)
            jchr_frames.append(df_i)
        except Exception as exc:
            warnings.append(f"failed to normalize jchr pdf {p.name}: {exc}")
            logger.exception("Failed JCHR normalization")
    jchr_df = pd.concat(jchr_frames, ignore_index=True) if jchr_frames else pd.DataFrame(columns=["division_or_code","category"]) 
    logger.info("Normalized JCHR rows: %d", len(jchr_df))

    # Optional XER parsing
    xer_frames: list[pd.DataFrame] = []
    if discovered.get("xer"):
        for xpath in discovered.get("xer", []):
            p = Path(xpath)
            try:
                df_i, rep = normalize_xer(str(p))
                if rep.get("warnings"):
                    warnings.extend([f"xer {p.name}: {w}" for w in rep["warnings"]])
                if not df_i.empty:
                    xer_frames.append(df_i)
            except Exception as exc:
                warnings.append(f"failed to parse xer {p.name}: {exc}")
    # We don't write a dedicated XER CSV in this baseline; could extend later

    # Build crosswalk/master
    master_df, cross_report = build_master(forecast_df, budget_df, jchr_df, knowledge)

    end_ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = Manifest(
        project_id=args.project_id,
        period=args.period,
        run_started_at=start_ts,
        run_finished_at=end_ts,
        version=__version__,
        inputs_discovered=discovered,
        knowledge_loaded=list(knowledge.get("loaded_files", [])) if isinstance(knowledge, dict) else [],
        warnings=warnings,
        files_seen=discovered,
        header_maps=header_maps,
        coverage={"forecasts": coverage_per_file, "crosswalk": cross_report.get("coverage_percent", {})},
    )
    from .writer import write_outputs as _write_outputs
    _write_outputs(out_dir, forecast_df, budget_df, jchr_df, master_df, manifest, logger)

    logger.info("Wrote outputs to %s", out_dir)
    if args.print_maps:
        # Print header maps and coverage
        if header_maps:
            print("\nHeader maps:")
            for fname, mapping in header_maps.items():
                print(f"- {fname}")
                for raw, meta in mapping.items():
                    print(f"  {raw} -> {meta.get('canonical')} ({meta.get('source')}, {meta.get('score')})")
        if coverage_per_file:
            print("\nCoverage per forecast file:")
            for fname, cov in coverage_per_file.items():
                print(f"- {fname}: {cov}%")
        if cross_report.get("coverage_percent"):
            print("\nCrosswalk coverage:")
            for k, v in cross_report["coverage_percent"].items():
                print(f"- {k}: {v}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())


