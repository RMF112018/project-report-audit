from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd
import yaml
from rapidfuzz import fuzz, process

from .utils import load_json_safe, load_yaml_safe, safe_str


def _normalize_label(s: str) -> str:
    s = safe_str(s).lower()
    # collapse non-alnum to single space
    out = []
    prev_space = False
    for ch in s:
        if ch.isalnum():
            out.append(ch)
            prev_space = False
        else:
            if not prev_space:
                out.append(" ")
            prev_space = True
    return "".join(out).strip()


def normalize_header(label: str, synonyms_block: Mapping[str, Any], *, fuzzy_threshold: int = 85) -> Tuple[str, int, str]:
    """Map a raw header to a canonical header using synonyms and fuzzy matching.

    synonyms_block can be one of:
      - flat dict: { alias: canonical }
      - dict of domains: { 'forecast': {...}, 'budget': {...}, 'jchr': {...} }

    Returns (canonical, score, source) with source in {'exact','synonym','fuzzy','raw'}.
    """
    raw = safe_str(label)
    if raw == "":
        return "", 0, "raw"

    # Build alias -> canonical map
    alias_to_canonical: Dict[str, str] = {}
    if synonyms_block and isinstance(synonyms_block, Mapping):
        # If domains present, merge them
        domains = ["forecast", "budget", "jchr"]
        if any(k in synonyms_block for k in domains):
            for d in domains:
                m = synonyms_block.get(d)  # type: ignore[index]
                if isinstance(m, Mapping):
                    for a, c in m.items():
                        alias_to_canonical[safe_str(a)] = safe_str(c)
        else:
            for a, c in synonyms_block.items():  # type: ignore[assignment]
                alias_to_canonical[safe_str(a)] = safe_str(c)

    # exact canonical passthrough if the label itself is already a canonical value
    canonical_values = set(alias_to_canonical.values()) if alias_to_canonical else set()
    if raw in canonical_values:
        return raw, 100, "exact"

    # direct synonym hit
    if raw in alias_to_canonical:
        return alias_to_canonical[raw], 100, "synonym"

    norm_raw = _normalize_label(raw)
    # try normalized-keys match
    norm_index: Dict[str, str] = { _normalize_label(k): v for k, v in alias_to_canonical.items() }
    if norm_raw in norm_index:
        return norm_index[norm_raw], 100, "synonym"

    # fuzzy across candidates (both keys and canonical values)
    candidates = list(set(list(alias_to_canonical.keys()) + list(canonical_values)))
    if candidates:
        best = process.extractOne(norm_raw, candidates, scorer=fuzz.token_sort_ratio)
        if best:
            candidate, score, _ = best
            if score >= fuzzy_threshold:
                # map to canonical if candidate is an alias; otherwise candidate is canonical already
                canonical = alias_to_canonical.get(candidate, candidate)
                return canonical, int(score), "fuzzy"

    # fall back to raw
    return raw, 0, "raw"


def load_all_knowledge(knowledge_dir: os.PathLike | str | None) -> Dict[str, Any]:
    """Load knowledge files (json/yaml/csv) and merge into a single structure.

    Returns a dict with keys: synonyms, patterns, thresholds, policy, risk_guidance, code_dicts.
    Prints which files were loaded.
    """
    result: Dict[str, Any] = {
        "synonyms": {"budget": {}, "jchr": {}, "forecast": {}},
        "patterns": {"regexes": {}, "normalizations": [], "heuristics": []},
        "thresholds": {},
        "policy": {},
        "risk_guidance": {},
        "code_dicts": {"cost": None, "csi": None},
    }

    loaded_files: List[str] = []
    warnings: List[str] = []

    if not knowledge_dir:
        print("No knowledge_dir specified; loaded 0 files")
        return result

    root = Path(knowledge_dir)
    if not root.exists():
        print(f"knowledge_dir not found: {root}")
        return result

    def _read_any(path: Path) -> Any:
        if path.suffix.lower() in {".yaml", ".yml"}:
            return load_yaml_safe(path)
        if path.suffix.lower() == ".json":
            return load_json_safe(path)
        return None

    # Synonyms files
    syn_files: List[Path] = []
    syn_files += list(root.glob("**/data_dictionary_synonyms*.json"))
    syn_files += list(root.glob("**/data_dictionary_synonyms*.y*ml"))
    # also accept any file containing a 'synonyms' or 'header_synonyms' key
    for path in sorted(set(syn_files)):
        try:
            data = _read_any(path) or {}
        except Exception as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        block = data.get("synonyms") or data.get("header_synonyms") or data
        if isinstance(block, dict):
            # domain-aware merge if keys exist; else merge to all
            domains = ["budget", "jchr", "forecast"]
            if any(k in block for k in domains):
                for d in domains:
                    m = block.get(d)  # type: ignore[index]
                    if isinstance(m, dict):
                        result["synonyms"][d].update({str(k): str(v) for k, v in m.items()})
            else:
                # flat mapping applies to all domains
                for d in domains:
                    result["synonyms"][d].update({str(k): str(v) for k, v in block.items()})
            loaded_files.append(str(path))

    # Patterns files
    pat_files: List[Path] = []
    pat_files += list(root.glob("**/known_problem_patterns.json"))
    pat_files += list(root.glob("**/known_problem_patterns.y*ml"))
    for path in sorted(set(pat_files)):
        try:
            data = _read_any(path) or {}
        except Exception as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        patt = data.get("patterns", data)
        if isinstance(patt, dict):
            regexes = patt.get("regexes") or {}
            if isinstance(regexes, dict):
                result["patterns"]["regexes"].update(regexes)
            norms = patt.get("normalizations") or []
            if isinstance(norms, list):
                result["patterns"]["normalizations"].extend(norms)
            heurs = patt.get("heuristics") or []
            if isinstance(heurs, list):
                result["patterns"]["heuristics"].extend(heurs)
            loaded_files.append(str(path))

    # Thresholds
    thr_files: List[Path] = []
    thr_files += list(root.glob("**/exception_thresholds_rules.json"))
    thr_files += list(root.glob("**/exception_thresholds_rules.y*ml"))
    for path in sorted(set(thr_files)):
        try:
            data = _read_any(path) or {}
        except Exception as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        block = data.get("thresholds") or data.get("exception_thresholds_rules") or data
        if isinstance(block, dict):
            result["thresholds"].update(block)
            loaded_files.append(str(path))

    # Policy
    pol_files: List[Path] = []
    pol_files += list(root.glob("**/hb_evm_policy.json"))
    pol_files += list(root.glob("**/hb_evm_policy.y*ml"))
    for path in sorted(set(pol_files)):
        try:
            data = _read_any(path) or {}
        except Exception as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        if isinstance(data, dict):
            result["policy"].update(data.get("policy") or data)
            loaded_files.append(str(path))

    # Risk guidance
    rg_files: List[Path] = []
    rg_files += list(root.glob("**/risk_ratio_guidance.json"))
    rg_files += list(root.glob("**/risk_ratio_guidance.y*ml"))
    for path in sorted(set(rg_files)):
        try:
            data = _read_any(path) or {}
        except Exception as exc:
            warnings.append(f"failed to read {path}: {exc}")
            continue
        if isinstance(data, dict):
            result["risk_guidance"].update(data.get("risk_guidance") or data)
            loaded_files.append(str(path))

    # Code dicts (CSV/XLSX)
    code_files = list(root.glob("**/*.csv")) + list(root.glob("**/*.xlsx")) + list(root.glob("**/*.xls"))
    for path in sorted(set(code_files)):
        stem = path.stem.lower()
        try:
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)
        except Exception:
            continue
        # crude heuristics by filename
        if any(tok in stem for tok in ["cost", "costcode", "cost_code", "code_dict"]):
            result["code_dicts"]["cost"] = df
            loaded_files.append(str(path))
        elif "csi" in stem:
            result["code_dicts"]["csi"] = df
            loaded_files.append(str(path))

    if loaded_files:
        print("Loaded knowledge files:")
        for f in loaded_files:
            print(f" - {f}")
    else:
        print("No knowledge files loaded")

    # Surface loaded files list in result for manifest usage
    result["loaded_files"] = loaded_files
    return result


def load_header_synonyms(knowledge_dir: os.PathLike | str | None) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Backward-compatible header synonyms loader from YAML files only.

    Returns a tuple of (synonyms_map, loaded_files, warnings)
    """
    synonyms: Dict[str, str] = {}
    loaded: List[str] = []
    warnings: List[str] = []

    if not knowledge_dir:
        return synonyms, loaded, warnings

    root = Path(knowledge_dir)
    if not root.exists():
        warnings.append(f"knowledge_dir not found: {root}")
        return synonyms, loaded, warnings

    for path in sorted(root.glob("**/*.y*ml")):
        try:
            data = load_yaml_safe(path)
        except Exception as exc:
            warnings.append(f"failed to read YAML {path}: {exc}")
            continue

        header_map = {}
        if isinstance(data, dict):
            if isinstance(data.get("header_synonyms"), dict):
                header_map = data.get("header_synonyms") or {}
            elif isinstance(data.get("synonyms"), dict):
                header_map = data.get("synonyms") or {}
            else:
                # Allow flat dicts to act as header map
                header_map = data

        if not isinstance(header_map, dict):
            warnings.append(f"YAML {path} did not contain a mapping; skipping")
            continue

        loaded.append(str(path))
        for k, v in header_map.items():
            if not isinstance(k, str) or not isinstance(v, str):
                warnings.append(f"Invalid synonym in {path}: {k!r} -> {v!r}")
                continue
            synonyms[k] = v

    return synonyms, loaded, warnings


