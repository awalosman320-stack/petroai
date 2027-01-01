"""Read CSV and Excel files into DataFrames without altering values."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

SUPPORTED = {".csv": "csv", ".txt": "csv", ".xlsx": "excel", ".xls": "excel"}
MAX_BYTES = 200 * 1024 * 1024


class DataLoadError(ValueError):
    """The file could not be read as a table."""


def file_format(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise DataLoadError(
            f"Unsupported file type '{ext}'. Use CSV or Excel (.xlsx). PDFs arrive in Phase 11."
        )
    return SUPPORTED[ext]


def excel_sheets(data: bytes) -> list[str]:
    return list(pd.ExcelFile(io.BytesIO(data)).sheet_names)


def load_table(data: bytes, filename: str, sheet: str | int = 0) -> pd.DataFrame:
    if not data:
        raise DataLoadError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise DataLoadError("File is larger than 200 MB.")
    kind = file_format(filename)
    try:
        if kind == "excel":
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet)
        else:
            text = None
            for encoding in ("utf-8-sig", "latin-1"):
                try:
                    text = data.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if text is None:  # unreachable: latin-1 decodes any bytes
                raise DataLoadError("Could not decode the file.")
            try:
                delimiter = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
            df = pd.read_csv(io.StringIO(text), sep=delimiter)
    except DataLoadError:
        raise
    except Exception as exc:  # pandas raises many types for malformed files
        raise DataLoadError(f"Could not read {filename}: {exc}") from exc
    if df.empty or df.shape[1] == 0:
        raise DataLoadError("No rows or columns found in the file.")
    df.columns = [str(c).strip() for c in df.columns]
    return df
