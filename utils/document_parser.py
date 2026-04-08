"""
utils/document_parser.py
─────────────────────────
Parses uploaded files into plain text for RAG,
and into a pandas DataFrame for tabular files (CSV/Excel).

SUPPORTED FORMATS:
  .pdf   → PyPDF2   (reads each page, joins with newlines)
  .docx  → python-docx (reads each paragraph)
  .csv   → pandas read_csv
  .xlsx  → pandas read_excel
"""

import io
import PyPDF2
import pandas as pd
from docx import Document


def parse_file(file_bytes: bytes, filename: str) -> dict:
    """
    Parse an uploaded file into text (and optionally a DataFrame).

    Returns
    -------
    {
        "text"      : str | None      — extracted plain text
        "dataframe" : DataFrame | None — only for CSV/Excel
        "error"     : str | None      — error message if parsing failed
    }
    """
    name   = filename.lower()
    result = {"text": None, "dataframe": None, "error": None}

    try:
        if name.endswith(".pdf"):
            result["text"] = _parse_pdf(file_bytes)

        elif name.endswith(".docx"):
            result["text"] = _parse_docx(file_bytes)

        elif name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
            result["dataframe"] = df
            result["text"]      = _dataframe_to_text(df, filename)

        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(file_bytes))
            result["dataframe"] = df
            result["text"]      = _dataframe_to_text(df, filename)

        else:
            result["error"] = (
                f"Unsupported file: '{filename}'. "
                "Please upload a PDF, DOCX, CSV, or Excel file."
            )

    except Exception as e:
        result["error"] = f"Failed to parse '{filename}': {str(e)}"

    return result


# ── Private helpers ───────────────────────────────────────────────────────────

def _parse_pdf(file_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    pages  = [page.extract_text() for page in reader.pages if page.extract_text()]
    return "\n\n".join(pages)


def _parse_docx(file_bytes: bytes) -> str:
    doc    = Document(io.BytesIO(file_bytes))
    paras  = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paras)


def _dataframe_to_text(df: pd.DataFrame, filename: str) -> str:
    """
    Convert a DataFrame into a human-readable text summary.
    This text gets embedded into FAISS so users can ask questions
    like "what is the average sales?" even for tabular data.
    """
    return "\n".join([
        f"Dataset: {filename}",
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
        f"Columns: {', '.join(df.columns.tolist())}",
        "",
        "Data types:",
        *[f"  {col}: {dtype}" for col, dtype in df.dtypes.items()],
        "",
        "Summary statistics:",
        df.describe(include="all").to_string(),
        "",
        "First 10 rows:",
        df.head(10).to_string(index=False),
    ])
