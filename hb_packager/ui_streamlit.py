from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
# Workaround for PyInstaller: streamlit reads its version via importlib.metadata.
# Some bundles may miss distribution metadata; provide a safe fallback.
try:  # pragma: no cover
    import importlib.metadata as _ilm
    _orig_version = _ilm.version
    def _safe_version(dist_name: str) -> str:
        try:
            return _orig_version(dist_name)
        except Exception:
            if dist_name.lower() == "streamlit":
                return "0.0.0"
            raise
    _ilm.version = _safe_version  # type: ignore[assignment]
except Exception:
    pass

import streamlit as st

# Support running via `streamlit run hb_packager/ui_streamlit.py` (no package context)
try:  # pragma: no cover
    from .runner import run_packager  # type: ignore
except Exception:  # ImportError when no package context
    try:
        from hb_packager.runner import run_packager  # type: ignore
    except Exception:
        import sys
        # add repo root to sys.path
        sys.path.append(str(Path(__file__).resolve().parents[1]))
        from hb_packager.runner import run_packager  # type: ignore


def _resolve_special_path(text: str) -> Path:
    raw = (text or "").strip()
    expanded = os.path.expandvars(os.path.expanduser(raw))
    # Handle @knowledge alias
    if raw.startswith("@knowledge") or raw.startswith("@k"):
        base = os.environ.get("HB_KNOWLEDGE_DIR") or os.environ.get("KNOWLEDGE_DIR") or "./knowledge"
        suffix = raw.split(":", 1)[1] if ":" in raw else ""
        expanded = os.path.join(base, suffix) if suffix else base
        expanded = os.path.expandvars(os.path.expanduser(expanded))
    p = Path(expanded)
    if not p.is_absolute():
        p = Path.cwd() / p
    return p.resolve()


def _write_uploads(files: List[st.runtime.uploaded_file_manager.UploadedFile], base_dir: Path) -> List[str]:
    base_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    for f in files:
        # Sanitize name
        name = Path(f.name).name
        out_path = base_dir / name
        with open(out_path, "wb") as fp:
            fp.write(f.getbuffer())
        saved.append(str(out_path.resolve()))
    return saved


def _zip_outputs(out_dir: Path) -> bytes:
    mem = io.BytesIO()
    with ZipFile(mem, mode="w", compression=ZIP_DEFLATED) as zf:
        for p in out_dir.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_dir))
    mem.seek(0)
    return mem.read()


def main():
    st.set_page_config(page_title="HB Packager", layout="wide")
    st.title("HB Packager")

    # Sidebar controls
    with st.sidebar:
        project_id = st.text_input("Project ID", value="")
        period = st.text_input("Period (YYYY-MM)", value="")
        knowledge_dir = st.text_input("Knowledge directory", value="./knowledge")
        # Compute default output dir on first render
        if "_out_dir_default" not in st.session_state:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            st.session_state["_out_dir_default"] = str((Path.home() / "Documents/HB-Packager/outputs" / ts).resolve())
        out_dir_input = st.text_input("Output directory", value=st.session_state.get("_out_dir_default", ""))
        print_maps = st.checkbox("Print header maps to console", value=False)
        dry_run = st.checkbox("Dry run (no EVA)", value=False)

        cols_btn = st.columns(2)
        with cols_btn[0]:
            if st.button("Open Outputs Folder", use_container_width=True):
                try:
                    subprocess.call(["open", _resolve_special_path(out_dir_input)])
                except Exception:
                    pass
        with cols_btn[1]:
            resolved_knowledge_sidebar = _resolve_special_path(knowledge_dir)
            if resolved_knowledge_sidebar.exists():
                if st.button("Open Knowledge Folder", use_container_width=True):
                    try:
                        subprocess.call(["open", resolved_knowledge_sidebar])
                    except Exception:
                        pass

    st.write("Upload input files (CSV, XLSX, PDF, XER)")
    uploads = st.file_uploader("Inputs", accept_multiple_files=True, type=["csv", "xlsx", "pdf", "xer"])  # type: ignore[arg-type]

    if "session_upload_dir" not in st.session_state:
        st.session_state["session_upload_dir"] = str((Path(".ui_uploads") / str(uuid.uuid4())).resolve())
    session_upload_dir = Path(st.session_state["session_upload_dir"])  # type: ignore[assignment]

    run_clicked = st.button("Run Packaging", type="primary")

    if run_clicked:
        try:
            # Persist uploads
            input_paths: List[str] = []
            if uploads:
                input_paths = _write_uploads(uploads, session_upload_dir)

            # Resolve dirs
            out_root = _resolve_special_path(out_dir_input)
            # If out root exists, create a unique session subfolder to avoid overwrites
            out_root.mkdir(parents=True, exist_ok=True)
            run_dir = out_root / f"run-{uuid.uuid4().hex[:8]}"
            out_dir = run_dir
            out_dir.mkdir(parents=True, exist_ok=True)

            # Knowledge dir hint if missing
            resolved_knowledge = _resolve_special_path(knowledge_dir)
            if not resolved_knowledge.exists():
                st.info("Knowledge directory not found. See the knowledge checklist at https://example.com/knowledge-checklist")

            # Run packager
            with st.spinner("Running packaging..."):
                result = run_packager(
                    input_paths=input_paths,
                    knowledge_dir=str(resolved_knowledge),
                    out_dir=str(out_dir),
                    project_id=(project_id or None),
                    period=(period or None),
                    print_maps=print_maps,
                    dry_run=dry_run,
                )

            # Support both legacy {manifest, outputs} and new flat structure
            outputs: Dict[str, str] = result.get("outputs", {})
            if not outputs:
                outputs = {
                    "forecast": "",
                    "budget": "",
                    "jchr": "",
                    "master": "",
                    "manifest": "",
                }

            knowledge_loaded = result.get("knowledge_loaded", [])
            files_seen = result.get("files_seen", {})
            header_maps_rows = result.get("header_maps", {})  # file -> list of rows
            coverage = result.get("coverage", {})
            unmapped = result.get("unmapped", {})
            warnings_list = result.get("warnings", [])

            # Create a pseudo-manifest dict for downstream rendering
            manifest: Dict[str, Any] = {
                "knowledge_loaded": knowledge_loaded,
                "inputs_discovered": files_seen,
                "header_maps": header_maps_rows,
                "coverage": coverage,
                "unmapped": unmapped,
                "warnings": warnings_list,
            }

            st.success("Packaging completed.")
            if manifest.get("warnings"):
                st.warning("\n".join([str(x) for x in manifest.get("warnings", [])]))

            # Knowledge files loaded
            with st.expander("Knowledge files loaded", expanded=True):
                files = manifest.get("knowledge_loaded", [])
                if files:
                    for f in files:
                        st.write(f)
                else:
                    st.write("None")

            # Discovered inputs
            with st.expander("Discovered inputs", expanded=True):
                st.json(manifest.get("inputs_discovered", {}))

            # Header maps (one expander per input file; cap to 20 rows)
            with st.expander("Header maps", expanded=False):
                header_maps = manifest.get("header_maps", {}) or {}
                if not header_maps:
                    st.write("No header map provided for this source")
                for fname, rows in header_maps.items():
                    with st.expander(fname, expanded=False):
                        if not rows:
                            st.write("No header map provided for this source")
                        else:
                            capped = rows[:20] if isinstance(rows, list) else []
                            # Normalize keys
                            norm_rows = []
                            for r in capped:
                                norm_rows.append({
                                    "raw_label": r.get("raw") or r.get("raw_label"),
                                    "canonical": r.get("canonical"),
                                    "score": r.get("score"),
                                    "source_method": r.get("source") or r.get("source_method"),
                                })
                            st.dataframe(pd.DataFrame(norm_rows))

            # Coverage by file and crosswalk
            with st.expander("Coverage", expanded=False):
                cov = manifest.get("coverage", {}) or {}
                if cov:
                    st.subheader("Coverage (per file)")
                    rows_cov = []
                    for fname, rec in cov.items():
                        if isinstance(rec, dict):
                            rows_cov.append({
                                "file": fname,
                                "rows_with_cost_code": rec.get("rows_with_code"),
                                "total_rows": rec.get("total_rows"),
                                "%": rec.get("percent"),
                            })
                    if rows_cov:
                        st.table(pd.DataFrame(rows_cov))

            # Unmapped codes per source (if present)
            with st.expander("Unmapped (if available)", expanded=False):
                unmapped = manifest.get("unmapped", {}) or {}
                if not unmapped:
                    st.write("Not available")
                else:
                    for src, items in unmapped.items():
                        st.markdown(f"**{src}**")
                        st.json(items)

            # Downloads
            with st.expander("Downloads", expanded=True):
                for label, path in outputs.items():
                    try:
                        p = Path(path)
                        if p.exists() and p.is_file():
                            data = p.read_bytes()
                            st.download_button(
                                label=f"Download {p.name}",
                                file_name=p.name,
                                mime="text/csv" if p.suffix == ".csv" else "application/json",
                                data=data,
                            )
                    except Exception:
                        pass

                # Zip of outputs
                try:
                    zip_bytes = _zip_outputs(Path(out_dir))
                    st.download_button(
                        label="Download ZIP of outputs",
                        file_name="hb_packager_outputs.zip",
                        mime="application/zip",
                        data=zip_bytes,
                    )
                except Exception:
                    st.warning("Could not create ZIP archive.")

            # Change Events section
            with st.expander("Change Events", expanded=False):
                ce = result.get("change_events", {})
                if ce:
                    st.write(f"Row count: {ce.get('row_count', 0)}")
                    cols = ce.get("columns") or []
                    if cols:
                        st.write("Columns:")
                        st.code(", ".join(cols))
                # Preview normalized CE
                ce_norm_path = outputs.get("change_events_normalized")
                if ce_norm_path and Path(ce_norm_path).exists():
                    try:
                        df_prev = pd.read_csv(ce_norm_path)
                        st.subheader("Change Events (preview)")
                        st.dataframe(df_prev.head(10))
                    except Exception:
                        pass
                # Owner exposure
                ce_owner = outputs.get("change_events_owner_exposure")
                if ce_owner and Path(ce_owner).exists():
                    try:
                        st.subheader("Owner exposure by cost code")
                        st.table(pd.read_csv(ce_owner).head(20))
                        st.download_button(
                            label="Download owner exposure (CSV)",
                            file_name=Path(ce_owner).name,
                            data=Path(ce_owner).read_bytes(),
                            mime="text/csv",
                        )
                    except Exception:
                        pass
                # Cost exposure
                ce_cost = outputs.get("change_events_cost_exposure")
                if ce_cost and Path(ce_cost).exists():
                    try:
                        st.subheader("Cost exposure by cost code")
                        st.table(pd.read_csv(ce_cost).head(20))
                        st.download_button(
                            label="Download cost exposure (CSV)",
                            file_name=Path(ce_cost).name,
                            data=Path(ce_cost).read_bytes(),
                            mime="text/csv",
                        )
                    except Exception:
                        pass

        except Exception as exc:
            st.warning(f"Run failed: {exc}")

    # Optional shutdown control
    if os.environ.get("HB_UI_ALLOW_SHUTDOWN") == "1":
        st.markdown("\n\n")
        if st.button("⚠️ Stop Server", type="secondary"):
            st.session_state["_shutdown"] = True
            import threading
            def _exit_soon():
                os._exit(0)
            threading.Timer(0.2, _exit_soon).start()
            st.experimental_rerun()


if __name__ == "__main__":
    main()


