"""Upload a messy CSV or Excel file and download the cleaned version.

Run with:  python -m streamlit run app.py
"""
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from cleaner import ConfigError, clean_dataset

CONFIG_DIR = Path(__file__).parent / "configs"


def read_upload(file) -> pd.DataFrame:
    """Read an upload as raw strings, the same way main.py reads CSVs."""
    options = {"dtype": str, "keep_default_na": False, "na_values": [""]}
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file, **options)
    data = file.getvalue()
    try:
        return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", **options)
    except UnicodeDecodeError:
        st.warning("The file is not UTF-8, so it was read as latin-1.")
        return pd.read_csv(io.BytesIO(data), encoding="latin-1", **options)


st.title("Data cleaner")

data_file = st.file_uploader("Messy data file", type=["csv", "xlsx"])
preset = st.selectbox("Config", sorted(p.name for p in CONFIG_DIR.glob("*.json")))
custom = st.file_uploader("Or upload your own config", type=["json"])

if data_file and st.button("Clean data"):
    try:
        raw = read_upload(data_file)
        text = (custom.getvalue().decode("utf-8-sig") if custom
                else (CONFIG_DIR / preset).read_text(encoding="utf-8"))
        result = clean_dataset(raw, json.loads(text))
    except ConfigError as error:
        st.error(f"This config does not fit the file.\n\n{error}")
    except Exception as error:  # show any other failure on the page
        st.error(f"Could not clean the file: {type(error).__name__}: {error}")
    else:
        left, middle, right = st.columns(3)
        left.metric("Rows in", len(raw))
        middle.metric("Clean rows", len(result.clean_df))
        right.metric("Quarantined", len(result.quarantine_df))
        st.dataframe(result.clean_df.head(50))
        st.download_button(
            "Download clean data",
            result.clean_df.to_csv(index=False),
            "clean.csv",
            "text/csv",
            on_click="ignore",
        )
        st.download_button(
            "Download rejected rows",
            result.quarantine_df.to_csv(index=False),
            "quarantine.csv",
            "text/csv",
            on_click="ignore",
        )
