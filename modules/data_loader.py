import csv
import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pandas.api import types as pdt
from scipy.io import arff


class DataLoadingError(Exception):
    pass


SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".arff"}
MAX_FILE_SIZE = 50 * 1024 * 1024          # 50 MB on disk
MAX_UNCOMPRESSED_SIZE = 500 * 1024 * 1024  
MAX_ROWS = 1_000_000
MAX_COLS = 1_000

_XLSX_SIGNATURE = b"PK\x03\x04"
_XLS_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1")  
_PLACEHOLDER_RE = re.compile(r"^\s*\??\s*$")          
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d+$")        
_ARFF_RELATION = re.compile(r"^\s*@relation\b", re.I | re.M)
_ARFF_ATTRIBUTE = re.compile(r"^\s*@attribute\b", re.I | re.M)
_ARFF_DATA = re.compile(r"^\s*@data\b", re.I | re.M)


def validate_file_size(file):
    if isinstance(file, (str, os.PathLike)):
        try:
            size = os.path.getsize(file)
        except OSError as exc:
            raise DataLoadingError(f"Unable to access the uploaded file: {exc}") from exc
    else:
        try:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(0)
        except (AttributeError, OSError, ValueError) as exc:
            raise DataLoadingError(
                f"Unable to determine the uploaded file size: {exc}") from exc

    if size == 0:
        raise DataLoadingError("The uploaded file is empty.")
    if size > MAX_FILE_SIZE:
        raise DataLoadingError(
            f"File too large. Maximum allowed size is {MAX_FILE_SIZE // (1024 * 1024)} MB.")


def get_filename(file):
    if isinstance(file, (str, os.PathLike)):
        return Path(file).name
    return getattr(file, "name", "uploaded_file")


def get_extension(file_name):
    return Path(file_name).suffix.lower()


def read_file(file):
    try:
        if isinstance(file, (str, os.PathLike)):
            with open(file, "rb") as f:
                return f.read()
        file.seek(0)
        content = file.read()
        file.seek(0)
        return content
    except Exception as exc:
        raise DataLoadingError(f"Unable to read the uploaded file: {exc}") from exc



def _check_xlsx_zip(content):
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            total = sum(info.file_size for info in zf.infolist())
            names = set(zf.namelist())
    except zipfile.BadZipFile as exc:
        raise DataLoadingError("The XLSX file is corrupted (invalid ZIP structure).") from exc
    if total > MAX_UNCOMPRESSED_SIZE:
        raise DataLoadingError(
            "The workbook expands to too much data "
            f"(more than {MAX_UNCOMPRESSED_SIZE // (1024 * 1024)} MB uncompressed).")
    if "xl/workbook.xml" not in names:
        raise DataLoadingError("This ZIP archive is not an Excel workbook.")


def validate_file_content(content, extension):
    if isinstance(content, str):
        content = content.encode("utf-8")

    if extension == ".xlsx":
        if content.startswith(_XLS_SIGNATURE):
            raise DataLoadingError(
                "This .xlsx file is either password-protected or an old .xls file "
                "renamed to .xlsx. Remove the password or re-save it as a real .xlsx.")
        if not content.startswith(_XLSX_SIGNATURE):
            raise DataLoadingError(
                "The file extension is XLSX, but its content does not match an XLSX file.")
        _check_xlsx_zip(content)
        return

    if extension == ".xls":
        if content.startswith(_XLSX_SIGNATURE):
            raise DataLoadingError(
                "The file extension is XLS, but its content is a modern XLSX workbook. "
                "Rename it to .xlsx.")
        if not content.startswith(_XLS_SIGNATURE):
            raise DataLoadingError(
                "The file extension is XLS, but its content does not match an XLS file.")
        return

    # .csv / .arff
    if content.startswith(_XLSX_SIGNATURE) or content.startswith(_XLS_SIGNATURE):
        raise DataLoadingError("The file contains Excel data but has a different extension.")

    utf16 = content.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not utf16 and b"\x00" in content[:8192]:
        raise DataLoadingError("The file looks binary, not like a text dataset.")

    if utf16:
        text = content.decode("utf-16", errors="replace")
    else:
        text = content.decode("utf-8-sig", errors="replace")

    is_arff = bool(_ARFF_RELATION.search(text) and _ARFF_ATTRIBUTE.search(text)
                   and _ARFF_DATA.search(text))
    if extension == ".arff" and not is_arff:
        raise DataLoadingError("The file does not have a valid ARFF structure.")
    if extension == ".csv" and is_arff:
        raise DataLoadingError("This is an ARFF file, not a CSV file.")


def _is_row_index(col):
    """True for a column that is just 0..n-1 or 1..n (a saved pandas index)."""
    if col.isna().any() or not pdt.is_numeric_dtype(col) or pdt.is_bool_dtype(col):
        return False
    values = col.to_numpy(dtype="float64")
    n = len(values)
    return bool(np.array_equal(values, np.arange(n)) or np.array_equal(values, np.arange(1, n + 1)))


def _placeholders_to_nan(df, notes):
    """Blank / whitespace-only / '?' text cells become NaN; numeric columns that were
    only text because of those placeholders are converted back to numbers."""
    for c in df.columns:
        s = df[c]
        if not (s.dtype == object or isinstance(s.dtype, pd.StringDtype)):
            continue
        as_text = s.astype("string")
        mask = as_text.str.match(_PLACEHOLDER_RE).fillna(False).to_numpy(dtype=bool)
        # real NaN are not "placeholders": only count cells that held text
        mask &= s.notna().to_numpy()
        if not mask.any():
            continue
        cleaned = s.mask(mask)
        non_null = cleaned.dropna()
        if len(non_null) and not non_null.astype(str).str.match(_LEADING_ZERO_RE).any():
            try:
                cleaned = pd.to_numeric(cleaned)
            except (ValueError, TypeError):
                pass
        df[c] = cleaned
        notes.append(f"{int(mask.sum())} blank or '?' value(s) in '{c}' were treated as missing.")
    return df


def validate_dataframe(df):
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataLoadingError("The file did not produce a valid dataset.")
    if df.shape[1] == 0:
        raise DataLoadingError("The dataset does not contain any columns.")
    if df.shape[1] > MAX_COLS or len(df) > MAX_ROWS:
        raise DataLoadingError(
            f"Dataset too large ({len(df):,} rows x {df.shape[1]} columns). "
            f"Limits: {MAX_ROWS:,} rows, {MAX_COLS} columns.")

    notes = list(df.attrs.get("loader_notes", []))
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Unnamed leftovers: empty columns and saved row indexes are dropped.
    keep = []
    for i, name in enumerate(df.columns):
        unnamed = name == "" or name.startswith("Unnamed:")
        col = df.iloc[:, i]
        if unnamed and col.isna().all():
            continue
        if unnamed and _is_row_index(col):
            notes.append("An unnamed column holding a row index was removed.")
            continue
        keep.append(i)
    df = df.iloc[:, keep].copy()

    if df.shape[1] == 0:
        raise DataLoadingError("The dataset does not contain any usable columns.")
    if any(c == "" or c.startswith("Unnamed:") for c in df.columns):
        raise DataLoadingError("The dataset contains empty column names. Please rename them.")
    if df.columns.duplicated().any():
        duplicates = sorted(set(df.columns[df.columns.duplicated()].tolist()))
        raise DataLoadingError(
            f"Duplicate column names detected: {duplicates}. "
            "Please rename them before importing.")

    df = _placeholders_to_nan(df, notes)

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise DataLoadingError("The dataset contains no usable rows.")

    df.attrs["loader_notes"] = notes
    return df


def _detect_delimiter(text):
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    try:
        found = csv.Sniffer().sniff(text[:100_000], delimiters=",;\t|").delimiter
        if found in first_line:
            return found
    except csv.Error:
        pass
    counts = {d: first_line.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","     


def _decode_csv(content, encoding, notes):
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    try:
        return content.decode(encoding)
    except UnicodeDecodeError:
        if encoding != "utf-8-sig":
            raise
    for fallback in ("cp1252", "latin-1"):         
        try:
            text = content.decode(fallback)
            notes.append(f"The file is not UTF-8; it was decoded as {fallback}.")
            return text
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, "undecodable")  


def load_csv(content, encoding="utf-8-sig"):
    notes = []
    try:
        if isinstance(content, bytes):
            text = _decode_csv(content, encoding, notes)
        else:
            text = content
        if not isinstance(text, str) or "\x00" in text:
            raise DataLoadingError("Could not parse this CSV file. The content is invalid.")
        if not text.strip():
            raise DataLoadingError("The CSV file is empty.")

        sep = _detect_delimiter(text)
        df = pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="error",
                         skip_blank_lines=True)

        if not isinstance(df.index, pd.RangeIndex):
            raise DataLoadingError(
                "Some rows have more fields than the header. Check the delimiter and "
                "quoting of the file.")


        try:
            raw_header = next(csv.reader(io.StringIO(text), delimiter=sep,
                                         skipinitialspace=False))
            if len(raw_header) == df.shape[1]:
                df.columns = [h.strip() for h in raw_header]
        except (StopIteration, csv.Error):
            pass

        if notes:
            df.attrs["loader_notes"] = notes
        return df

    except DataLoadingError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataLoadingError("The CSV file contains no data.") from exc
    except UnicodeDecodeError as exc:
        raise DataLoadingError(
            f"Unable to decode the CSV using {encoding}. Try another encoding.") from exc
    except LookupError as exc:
        raise DataLoadingError(f"Unknown CSV encoding '{encoding}'. Try another encoding.") from exc
    except (pd.errors.ParserError, ValueError, csv.Error) as exc:
        raise DataLoadingError(
            "Could not parse this CSV file. Check its delimiter and structure. "
            f"Details: {exc}") from exc

def validate_excel_formulas(content):
    workbook = None
    try:
        workbook = load_workbook(io.BytesIO(content), data_only=False, read_only=True)
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if getattr(cell, "data_type", "n") == "f":
                        raise DataLoadingError(
                            f"Formula detected in worksheet '{sheet.title}', cell "
                            f"{cell.coordinate}. Please replace formulas with their "
                            "calculated values before importing.")
    except DataLoadingError:
        raise
    except Exception as exc:
        raise DataLoadingError(f"Unable to validate Excel formulas: {exc}") from exc
    finally:
        if workbook is not None:
            workbook.close()


def _header_text(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def load_excel(content, extension):
    try:
        engine = "openpyxl" if extension == ".xlsx" else "xlrd"
        with pd.ExcelFile(io.BytesIO(content), engine=engine) as xl:
            sheets = xl.sheet_names
            if len(sheets) != 1:
                raise DataLoadingError(
                    f"This workbook contains {len(sheets)} worksheets. "
                    "Your project accepts Excel files with exactly one worksheet. "
                    "Please keep only one worksheet and upload the file again.")
            if extension == ".xlsx":
                validate_excel_formulas(content)
            raw = pd.read_excel(xl, sheet_name=sheets[0], header=None)

        raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        if raw.empty:
            raise DataLoadingError("The worksheet is empty.")


        pos = 0
        if raw.shape[1] > 1:
            for i in range(min(20, len(raw))):
                if raw.iloc[i].notna().sum() >= 2:
                    pos = i
                    break

        header = [_header_text(v) for v in raw.iloc[pos]]
        df = raw.iloc[pos + 1:].reset_index(drop=True)
        df.columns = header
        return df.infer_objects()

    except DataLoadingError:
        raise
    except ImportError as exc:
        raise DataLoadingError(f"A required Excel reader is not installed: {exc}") from exc
    except Exception as exc:
        if "encrypt" in str(exc).lower() or "password" in str(exc).lower():
            raise DataLoadingError(
                "This Excel file is password-protected. Remove the password and retry.") from exc
        raise DataLoadingError(
            "Could not read this Excel file. It may be corrupted or incorrectly "
            f"formatted. Details: {exc}") from exc


_ARFF_TYPES = {"numeric", "nominal", "string", "date"}

def load_arff(content):
    try:
        if isinstance(content, bytes):
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("latin-1")
        else:
            text = content
        if not isinstance(text, str):
            raise DataLoadingError("Could not read this ARFF file. The content is invalid.")

        data, meta = arff.loadarff(io.StringIO(text))

        for name, typ in zip(meta.names(), meta.types()):
            if str(typ).lower() not in _ARFF_TYPES:
                raise DataLoadingError(
                    f"Unsupported ARFF attribute type '{typ}' in column '{name}'.")

        df = pd.DataFrame(data)
        for c in df.columns:
            if df[c].dtype == object:
                decoded = df[c].map(
                    lambda v: v.decode("utf-8", "replace") if isinstance(v, bytes) else v)
                df[c] = decoded.mask(decoded == "?")       # ARFF missing marker
        return df

    except DataLoadingError:
        raise
    except Exception as exc:
        raise DataLoadingError(
            "Could not read this ARFF file. Check its @relation, @attribute, and "
            f"@data sections. Details: {exc}") from exc

def load_data(file, csv_encoding="utf-8-sig"):
    file_name = get_filename(file)
    extension = get_extension(file_name)

    if extension not in SUPPORTED_FORMATS:
        raise DataLoadingError(
            f"Unsupported format: {extension or 'unknown'}.\n"
            "Accepted formats: CSV, XLSX, XLS, and ARFF.")

    validate_file_size(file)
    content = read_file(file)
    if not content:
        raise DataLoadingError("The uploaded file is empty.")

    validate_file_content(content, extension)

    if extension == ".csv":
        df = load_csv(content, encoding=csv_encoding)
    elif extension in {".xlsx", ".xls"}:
        df = load_excel(content, extension)
    elif extension == ".arff":
        df = load_arff(content)
    else:  # pragma: no cover
        raise DataLoadingError("Unsupported file format.")
    return validate_dataframe(df)