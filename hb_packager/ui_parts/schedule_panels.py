from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from ..schedule_analyzer import analyze_schedule, load_thresholds, ScheduleThresholds


def schedule_analysis_panel(
    tasks_csv_path: Optional[str],
    relationships_csv_path: Optional[str] = None,
    thresholds_yaml_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Render Streamlit panel for schedule QA metrics.

    Parameters should point to CSVs previously exported during the run or
    uploaded by the user. If a path is missing or invalid, a message is shown
    and the panel exits gracefully.
    """
    st.subheader("Schedule Analysis")

    if not tasks_csv_path or not Path(tasks_csv_path).exists():
        st.info("No schedule tasks CSV provided.")
        return {}

    try:
        tasks_df = pd.read_csv(tasks_csv_path)
    except Exception as exc:
        st.warning(f"Could not read tasks CSV: {exc}")
        return {}

    rel_df = None
    if relationships_csv_path and Path(relationships_csv_path).exists():
        try:
            rel_df = pd.read_csv(relationships_csv_path)
        except Exception:
            rel_df = None

    thresholds = load_thresholds(thresholds_yaml_path)
    result = analyze_schedule(tasks_df, rel_df, thresholds)

    metrics = result.get("metrics", {})
    violations = result.get("violations", [])

    cols = st.columns(3)
    cols[0].metric("Tasks", int(metrics.get("num_tasks", 0)))
    cols[1].metric("Links", int(metrics.get("num_links", 0)))
    cols[2].metric("Logic density", metrics.get("logic_density", 0.0))

    st.write({k: v for k, v in metrics.items() if k not in {"num_tasks", "num_links", "logic_density"}})

    if violations:
        st.error("\n".join(violations))
    else:
        st.success("No threshold violations detected.")

    return result


