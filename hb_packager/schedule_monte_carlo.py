from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import math
import random

import pandas as pd


def _try_import_chaospy():
    try:
        import chaospy as cp  # type: ignore
        return cp
    except Exception:
        return None


def _extract_task_durations(tasks_df: pd.DataFrame) -> List[Tuple[str, float, Optional[float], Optional[float]]]:
    """Return list of (task_id, most_likely, optimistic, pessimistic).

    Falls back to a single deterministic duration if only one column exists.
    Expected columns (any available subset):
      - duration (or dur)
      - optimistic_duration (or opt)
      - pessimistic_duration (or pess)
    """
    cols = {c.lower(): c for c in tasks_df.columns}
    get = lambda *names: next((cols[n] for n in names if n in cols), None)

    col_id = get("task_id", "id")
    col_ml = get("duration", "dur")
    col_opt = get("optimistic_duration", "opt")
    col_pess = get("pessimistic_duration", "pess")

    rows: List[Tuple[str, float, Optional[float], Optional[float]]] = []
    for _, r in tasks_df.iterrows():
        tid = str(r.get(col_id, "")).strip() if col_id else ""
        if not tid:
            continue
        ml = r.get(col_ml) if col_ml else None
        opt = r.get(col_opt) if col_opt else None
        pess = r.get(col_pess) if col_pess else None
        try:
            ml_f = float(ml) if ml is not None and ml != "" else math.nan
        except Exception:
            ml_f = math.nan
        try:
            opt_f = float(opt) if opt is not None and opt != "" else None
        except Exception:
            opt_f = None
        try:
            pess_f = float(pess) if pess is not None and pess != "" else None
        except Exception:
            pess_f = None
        if math.isnan(ml_f):
            continue
        rows.append((tid, ml_f, opt_f, pess_f))
    return rows


def simulate_project_duration(
    tasks_df: pd.DataFrame,
    n_samples: int = 2000,
    random_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Monte Carlo of project duration by summing task durations.

    This is a simplified estimator and does not respect logic; it provides a
    rough uncertainty band only. If optimistic/pessimistic columns are present,
    a triangular distribution is used; otherwise deterministic.

    If `chaospy` is available, it is used; otherwise a manual sampler is used.
    """
    if random_seed is not None:
        random.seed(random_seed)

    tasks = _extract_task_durations(tasks_df or pd.DataFrame())
    if not tasks:
        return {"warnings": ["No tasks with durations available for Monte Carlo"]}

    cp = _try_import_chaospy()
    samples: List[float] = []

    for _ in range(max(1, int(n_samples))):
        total = 0.0
        for _, ml, opt, pess in tasks:
            if cp and opt is not None and pess is not None:
                low = float(opt)
                high = float(pess)
                mode = float(ml)
                if high < low:
                    low, high = high, low
                try:
                    dist = cp.Triangular(low, mode, high)
                    total += float(dist.sample(1))
                except Exception:
                    total += float(mode)
            elif opt is not None and pess is not None:
                a = float(opt)
                b = float(pess)
                if b < a:
                    a, b = b, a
                total += random.triangular(a, b, float(ml))
            else:
                total += float(ml)
        samples.append(total)

    samples_sorted = sorted(samples)
    def percentile(p: float) -> float:
        if not samples_sorted:
            return float("nan")
        k = (len(samples_sorted) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return samples_sorted[int(k)]
        d0 = samples_sorted[f] * (c - k)
        d1 = samples_sorted[c] * (k - f)
        return d0 + d1

    return {
        "samples": len(samples_sorted),
        "p10": percentile(0.10),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
    }


