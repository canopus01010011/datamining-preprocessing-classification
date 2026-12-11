import os
import io
import csv
from pathlib import Path
import pandas as pd
from scipy.io import arff
from openpyxl import load_workbook



class DataLoadingError(Exception):
    pass


SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".arff"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


def validate_file_size(file):
    if isinstance(file, (str, os.PathLike)):
        try:
            size = os.path.getsize(file)
        except OSError as exc:
            raise DataLoadingError(
                f"Unable to access the uploaded file: {exc}"
            ) from exc
    else:
        try:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(0)
        except (AttributeError, OSError) as exc:
            raise DataLoadingError(
                f"Unable to determine the uploaded file size: {exc}"
            ) from exc

    if size == 0:
        raise DataLoadingError("The uploaded file is empty.")

    if size > MAX_FILE_SIZE:
        raise DataLoadingError(
            f"File too large. Maximum allowed size is "
            f"{MAX_FILE_SIZE // (1024 * 1024)} MB."
        )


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
        raise DataLoadingError(
            f"Unable to read the uploaded file: {exc}"
        ) from exc


def validate_dataframe(df):
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataLoadingError("The file did not produce a valid dataset")

    if df.empty:
        raise DataLoadingError(
            "The dataset is empty, It must contain at least one row."
        )

    if len(df.columns) == 0:
        raise DataLoadingError(
            "The dataset does not contain any columns"
        )
    
    df.columns = [
    str(column).strip() for column in df.columns
        ]

    if any(column == "" for column in df.columns):
        raise DataLoadingError(
        "The dataset contains empty column names. Please rename them."
        )

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise DataLoadingError(
            f"Duplicate column names detected: {duplicates}. "
            "Please rename them before importing."
        )

    df = df.dropna(how="all").reset_index(drop=True)

    if df.empty:
        raise DataLoadingError(
            "The dataset contains no usable rows."
        )

    return df


def load_csv(content, encoding="utf-8-sig"):
    try:
        text = content.decode(encoding) if isinstance(content, bytes) else content
        if not isinstance(text, str):
            raise DataLoadingError(
                "Could not parse this CSV file. The uploaded content is invalid."
            )

        df = pd.read_csv(
            io.StringIO(text),
            sep=None,
            engine="python",
            on_bad_lines="error"
        )

        return df

    except DataLoadingError:
        raise
    except UnicodeDecodeError as exc:
        raise DataLoadingError(
            f"Unable to decode CSV using {encoding}. "
            "Try another encoding."
        ) from exc
    except LookupError as exc:
        raise DataLoadingError(
            f"Unknown CSV encoding '{encoding}'. Try another encoding."
        ) from exc
    except (pd.errors.ParserError, ValueError, csv.Error) as exc:
        raise DataLoadingError(
            "Could not parse this CSV file. Check its delimiter "
            f"and structure. Details: {exc}"
        ) from exc


def validate_excel_formulas(content):

    workbook = None

    try:
        workbook = load_workbook(
            io.BytesIO(content),
            data_only=False,
            read_only=True
        )

        for sheet in workbook.worksheets:

            for row in sheet.iter_rows():

                for cell in row:

                    if cell.data_type == "f":
                        raise DataLoadingError(
                            f"Formula detected in worksheet "
                            f"'{sheet.title}', cell {cell.coordinate}. "
                            "Please replace formulas with their "
                            "calculated values before importing."
                        )

    except DataLoadingError:
        raise

    except Exception as exc:
        raise DataLoadingError(
            f"Unable to validate Excel formulas: {exc}"
        ) from exc

    finally:
        if workbook is not None:
            workbook.close()

def load_excel(content, extension):
    try:
        engine = "openpyxl" if extension == ".xlsx" else "xlrd"

        excel_file = pd.ExcelFile(
            io.BytesIO(content),
            engine=engine
        )

        sheets = excel_file.sheet_names

        if len(sheets) != 1:
            raise DataLoadingError(
                f"This workbook contains {len(sheets)} worksheets. "
                "Your project accepts Excel files with exactly one worksheet. "
                "Please keep only one worksheet and upload the file again."
            )
        if extension == ".xlsx":
            validate_excel_formulas(content)
        raw_df = pd.read_excel(
            excel_file,
            sheet_name=sheets[0],
            header=None
        )

        header_row = 0
        for row_index, row in raw_df.head(20).iterrows():
            populated = [
                value for value in row
                if pd.notna(value) and str(value).strip()
            ]
            if len(populated) >= 2:
                header_row = row_index
                break

        if header_row > 0:
            raw_df.columns = [
                str(value).strip()
                if pd.notna(value)
                else ""
                for value in raw_df.iloc[header_row]
            ]
            df = raw_df.iloc[header_row + 1:].reset_index(drop=True)
        else:
            df = raw_df
            df.columns = [
                str(value).strip()
                if pd.notna(value)
                else ""
                for value in df.iloc[0]
            ]
            df = df.iloc[1:].reset_index(drop=True)

        while len(df.columns) > 0 and df.columns[0] == "":
            df = df.iloc[:, 1:]
        while len(df.columns) > 0 and df.columns[-1] == "":
            df = df.iloc[:, :-1]

        return df

    except DataLoadingError:
        raise

    except Exception as exc:
        raise DataLoadingError(
            "Could not read this Excel file. It may be corrupted, "
            f"password-protected, or incorrectly formatted. Details: {exc}"
        ) from exc




def load_arff(content):
    try:
        decoded_content = (
            content.decode("utf-8-sig")
            if isinstance(content, bytes)
            else content
        )
        if not isinstance(decoded_content, str):
            raise DataLoadingError(
                "Could not read this ARFF file. The uploaded content is invalid."
            )

        for line in decoded_content.splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0].lower() == "@attribute":
                column = parts[1]
                attribute_type = parts[2].lower()
                supported_attribute_type = (
                    attribute_type.startswith("{")
                    and attribute_type.endswith("}")
                ) or attribute_type in {
                    "numeric",
                    "integer",
                    "real",
                    "nominal",
                    "string",
                }
                if not supported_attribute_type:
                    raise DataLoadingError(
                        f"Unsupported ARFF attribute type "
                        f"'{parts[2]}' in column '{column}'."
                    )

        data, metadata = arff.loadarff(
            io.StringIO(decoded_content)
        )

        supported_types = {
            "numeric",
            "integer",
            "real",
            "nominal",
            "string"
        }

        for column, attribute_type in zip(
            metadata.names(),
            metadata.types()
        ):
            if attribute_type.lower() not in supported_types:
                raise DataLoadingError(
                    f"Unsupported ARFF attribute type "
                    f"'{attribute_type}' in column '{column}'."
                )

        df = pd.DataFrame(data)

        for column in df.select_dtypes(include=["object"]).columns:
            df[column] = df[column].apply(
                lambda value: (
                    value.decode("utf-8")
                    if isinstance(value, bytes)
                    else value
                )
            )

        return df

    except DataLoadingError:
        raise

    except Exception as exc:
        raise DataLoadingError(
            "Could not read this ARFF file. Check its @relation, "
            f"@attribute, and @data sections. Details: {exc}"
        ) from exc

def validate_file_content(content, extension):
    if isinstance(content, str):
        content = content.encode("utf-8")

    # Excel XLSX files use the ZIP file signature
    xlsx_signature = b"PK\x03\x04"

    # Older XLS files use the OLE Compound File signature
    xls_signature = bytes.fromhex("D0CF11E0A1B11AE1")

    if extension == ".xlsx":
        if not content.startswith(xlsx_signature):
            raise DataLoadingError(
                "The file extension is XLSX, but its content "
                "does not match an XLSX file."
            )

    elif extension == ".xls":
        if not content.startswith(xls_signature):
            raise DataLoadingError(
                "The file extension is XLS, but its content "
                "does not match an XLS file."
            )

    elif extension in {".csv", ".arff"}:

        if content.startswith(xlsx_signature) or \
           content.startswith(xls_signature):
            raise DataLoadingError(
                "The file contains Excel data but has a "
                "different extension."
            )

        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = None

        if text is not None:

            normalized_text = text.lstrip().lower()

            is_arff = (
                "@relation" in normalized_text
                and "@attribute" in normalized_text
                and "@data" in normalized_text
            )

            if extension == ".arff" and not is_arff:
                raise DataLoadingError(
                    "The file does not have a valid ARFF structure."
                )

            if extension == ".csv" and is_arff:
                raise DataLoadingError(
                    "This is an ARFF file, not a CSV file."
                )

def load_data(file, csv_encoding="utf-8-sig"):
    
    file_name = get_filename(file)
    extension = get_extension(file_name)

    if extension not in SUPPORTED_FORMATS:
        raise DataLoadingError(
            f"Unsupported format: {extension or 'unknown'}.\n"
            "Accepted formats: CSV, XLSX, XLS, and ARFF."
        )
    
    validate_file_size(file)
    content = read_file(file)

    validate_file_content(content, extension)

    if not content:
        raise DataLoadingError("The uploaded file is empty.")
    if extension == ".csv":
        df = load_csv(content, encoding=csv_encoding)
    elif extension in {".xlsx", ".xls"}:
        df = load_excel(content, extension)
    elif extension == ".arff":
        df = load_arff(content)
    else:
        raise DataLoadingError("Unsupported file format.")
    return validate_dataframe(df)

