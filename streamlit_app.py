"""
Part (b): Load the CSV from part (a) and browse images with a color palette.

Run from project root:
    streamlit run streamlit_app.py

Requires `dominant_colors.csv` from `python color_analysis.py` (after photos exist).

Why Streamlit here:
- It reruns the script top-to-bottom whenever you interact with a widget ("reactive" UI).
- `st.session_state` is a dict-like bag that survives reruns — we store the current image index there
  so Previous/Next buttons and the slider stay in sync-ish (see code below).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

# Default CSV next to this file (sidebar can upload a different one for grading / sharing)
DEFAULT_CSV = Path(__file__).resolve().parent / "dominant_colors.csv"

# Column names must match what `color_analysis.py` writes (`color_1` .. `color_5`).
COLOR_COLS = ["color_1", "color_2", "color_3", "color_4", "color_5"]


def load_table(csv_path: Path) -> pd.DataFrame:
    """Read CSV from disk and verify the shape we expect."""
    df = pd.read_csv(csv_path)
    required = ["filepath"] + COLOR_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Expected: {required}")
    return df


def hex_style(color_hex: str) -> str:
    """Tiny HTML snippet: a square div whose background is the HEX color."""
    # `unsafe_allow_html=True` is required because Streamlit normally escapes HTML for safety.
    return (
        f'<span style="display:inline-block;width:48px;height:48px;'
        f'margin:4px;border-radius:6px;border:1px solid #333;background:{color_hex};'
        f'vertical-align:middle;" title="{color_hex}"></span>'
    )


def main() -> None:
    # Page config should be the first Streamlit command (roughly) in the app.
    st.set_page_config(page_title="Dominant colors viewer", layout="centered")
    st.title("Dominant colors — browse one image at a time")
    st.caption("Assignment 3 (b): dominant colors as a palette under each photo (from CSV).")

    # --- Load data (disk default OR uploaded file) ---
    with st.sidebar:
        st.header("Data")
        csv_upload = st.file_uploader("Or upload dominant_colors.csv", type=["csv"])
        use_default = st.checkbox("Use default dominant_colors.csv on disk", value=True)

    if csv_upload is not None:
        df = pd.read_csv(csv_upload)
        required = ["filepath"] + COLOR_COLS
        missing = [c for c in required if c not in df.columns]
        if missing:
            st.error(f"CSV missing columns: {missing}. Expected header like: {required}")
            st.stop()
    elif use_default and DEFAULT_CSV.is_file():
        df = load_table(DEFAULT_CSV)
    else:
        st.warning("Upload a CSV or generate `dominant_colors.csv` with `python color_analysis.py`.")
        st.stop()

    n = len(df)
    # --- Navigation state ---
    # First visit: start at the first row. Later visits: reuse last index from session_state.
    if "idx" not in st.session_state:
        st.session_state.idx = 0
    # If you swap CSVs while the app runs, clamp so we never read past the end.
    st.session_state.idx = max(0, min(st.session_state.idx, n - 1))

    # Buttons call `st.rerun()` so the rest of the page refreshes with the updated index.
    col_prev, col_next, col_go = st.columns([1, 1, 4])
    with col_prev:
        if st.button("◀ Previous") and st.session_state.idx > 0:
            st.session_state.idx -= 1
            st.rerun()
    with col_next:
        if st.button("Next ▶") and st.session_state.idx < n - 1:
            st.session_state.idx += 1
            st.rerun()
    with col_go:
        # Slider directly writes the chosen index into session_state for this run.
        st.session_state.idx = st.slider(
            "Current image (0-based index)",
            min_value=0,
            max_value=n - 1,
            value=st.session_state.idx,
        )

    # pandas `iloc` grabs one row as a Series: filepath + 5 color strings
    row = df.iloc[st.session_state.idx]
    path = Path(str(row["filepath"]))

    st.subheader(f"Image {st.session_state.idx + 1} / {n}")
    st.caption(str(path))

    if path.is_file():
        # Streamlit can render local paths; `use_container_width` scales nicely in the browser.
        st.image(str(path), use_container_width=True)
    else:
        st.error(f"File not found (maybe path from another machine): {path}")

    st.markdown("**Dominant colors**")
    # Concatenate five HTML squares into one markdown blob (simple palette UI).
    swatches = "".join(hex_style(str(row[c])) for c in COLOR_COLS)
    st.markdown(swatches, unsafe_allow_html=True)
    # Also show literal HEX strings for copy/paste or grading screenshots.
    st.write({c: row[c] for c in COLOR_COLS})


if __name__ == "__main__":
    main()
