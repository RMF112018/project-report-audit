from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .utils import ensure_directory


@dataclass
class Manifest:
    project_id: Optional[str]
    period: Optional[str]
    run_started_at: str
    run_finished_at: str
    version: str
    inputs_discovered: Dict[str, List[str]]
    knowledge_loaded: List[str]
    warnings: List[str]
    # Optional richer context
    files_seen: Optional[Dict[str, List[str]]] = None
    header_maps: Optional[Dict[str, Dict[str, Any]]] = None
    coverage: Optional[Dict[str, Any]] = None
    outputs: Optional[Dict[str, str]] = None
    exposure_totals: Optional[Dict[str, float]] = None


def write_csv(df: pd.DataFrame, out_dir: os.PathLike | str, filename: str) -> Path:
    out_path = ensure_directory(out_dir) / filename
    df.to_csv(out_path, index=False)
    return out_path


def write_manifest(manifest: Manifest, out_dir: os.PathLike | str) -> Path:
    out_path = ensure_directory(out_dir) / "manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(manifest), f, indent=2)
    return out_path


def write_outputs(
    out_dir: os.PathLike | str,
    forecast_df: pd.DataFrame,
    budget_df: pd.DataFrame,
    jchr_df: pd.DataFrame,
    master_df: pd.DataFrame,
    manifest: Manifest,
    logger: Optional[Any] = None,
    *,
    ce_norm_df: Optional[pd.DataFrame] = None,
    ce_owner_df: Optional[pd.DataFrame] = None,
    ce_cost_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Write all CSV outputs and manifest.

    Returns absolute paths of outputs.
    """
    ensure_directory(out_dir)
    out_dir_path = Path(out_dir)

    paths: Dict[str, str] = {}
    paths["forecast_normalized_csv"] = str(write_csv(forecast_df, out_dir_path, "forecast_normalized.csv"))
    paths["budget_normalized_csv"] = str(write_csv(budget_df, out_dir_path, "budget_normalized.csv"))
    paths["jchr_normalized_csv"] = str(write_csv(jchr_df, out_dir_path, "jchr_normalized.csv"))
    paths["master_cost_codes_csv"] = str(write_csv(master_df, out_dir_path, "master_cost_codes.csv"))

    # Optional Change Events outputs
    if ce_norm_df is not None and not ce_norm_df.empty:
        p = out_dir_path / "change_events_normalized.csv"
        ce_norm_df.to_csv(p, index=False)
        paths["change_events_normalized"] = str(p.resolve())
    if ce_owner_df is not None and not ce_owner_df.empty:
        p = out_dir_path / "change_events_owner_exposure_by_cost_code.csv"
        ce_owner_df.to_csv(p, index=False)
        paths["change_events_owner_exposure"] = str(p.resolve())
    if ce_cost_df is not None and not ce_cost_df.empty:
        p = out_dir_path / "change_events_cost_exposure_by_cost_code.csv"
        ce_cost_df.to_csv(p, index=False)
        paths["change_events_cost_exposure"] = str(p.resolve())

    # Update manifest outputs and write
    manifest.outputs = paths
    manifest_path = write_manifest(manifest, out_dir_path)
    paths["manifest_json"] = str(manifest_path)

    if logger:
        logger.info("Wrote outputs: %s", paths)

    return paths


