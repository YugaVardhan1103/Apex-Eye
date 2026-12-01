"""Document and CSV upload parsing and preview helpers for ApexEye."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
from docx import Document
from pptx import Presentation
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.data_loader import load_interactions

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _empty_result(
    filename: str,
    file_type: str,
    status: str,
    message: str,
    *,
    is_interaction_csv: bool = False,
    interaction_note: str = "",
) -> dict[str, object]:
    return {
        "filename": filename,
        "file_type": file_type,
        "status": status,
        "message": message,
        "sections": [],
        "units": [],
        "preview_df": None,
        "is_interaction_csv": is_interaction_csv,
        "interaction_note": interaction_note,
    }


def _extract_pdf(filename: str, data_bytes: bytes) -> dict[str, object]:
    try:
        reader = PdfReader(BytesIO(data_bytes))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    return _empty_result(
                        filename,
                        "PDF",
                        "error",
                        f"'{filename}' is encrypted or password-protected and cannot be previewed.",
                    )
            except Exception:
                return _empty_result(
                    filename,
                    "PDF",
                    "error",
                    f"'{filename}' is encrypted or password-protected and cannot be previewed.",
                )

        if len(reader.pages) == 0:
            return _empty_result(filename, "PDF", "warning", f"'{filename}' contains 0 pages.")

        sections: list[tuple[str, str]] = []
        units: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            ref = f"Page {idx}"
            sections.append((ref, text if text else "(No extractable text on this page)"))
            if text:
                units.append((ref, text))

        if not units:
            return _empty_result(
                filename,
                "PDF",
                "warning",
                f"No extractable text was found in '{filename}'. This PDF appears to be scanned or image-only, so OCR is needed before questions can be detected.",
            )

        return {
            "filename": filename,
            "file_type": "PDF",
            "status": "ok",
            "message": f"Extracted text from {len(sections)} page(s).",
            "sections": sections,
            "units": units,
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (PdfReadError, Exception) as exc:
        return _empty_result(filename, "PDF", "error", f"Could not read PDF '{filename}': {exc}")


def _extract_docx(filename: str, data_bytes: bytes) -> dict[str, object]:
    if data_bytes.startswith(_OLE2_MAGIC):
        return _empty_result(
            filename,
            "DOCX",
            "error",
            f"'{filename}' appears to be encrypted or in legacy binary format and cannot be read as .docx.",
        )
    try:
        doc = Document(BytesIO(data_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    paragraphs.append(" | ".join(row_cells))
        if not paragraphs:
            return _empty_result(
                filename,
                "DOCX",
                "warning",
                f"No paragraph or table text was found in '{filename}'.",
            )
        units = [(f"Paragraph {idx}", para) for idx, para in enumerate(paragraphs, start=1)]
        return {
            "filename": filename,
            "file_type": "DOCX",
            "status": "ok",
            "message": f"Extracted {len(paragraphs)} non-empty paragraph(s).",
            "sections": [("Document Paragraphs", "\n\n".join(paragraphs))],
            "units": units,
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (BadZipFile, Exception) as exc:
        return _empty_result(
            filename,
            "DOCX",
            "error",
            f"Could not read Word document '{filename}': {exc}",
        )


def _extract_pptx(filename: str, data_bytes: bytes) -> dict[str, object]:
    if data_bytes.startswith(_OLE2_MAGIC):
        return _empty_result(
            filename,
            "PPTX",
            "error",
            f"'{filename}' appears to be encrypted or in legacy binary format and cannot be read as .pptx.",
        )
    try:
        prs = Presentation(BytesIO(data_bytes))
        if len(prs.slides) == 0:
            return _empty_result(filename, "PPTX", "warning", f"'{filename}' contains 0 slides.")

        sections: list[tuple[str, str]] = []
        units: list[tuple[str, str]] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = shape.text_frame.text.strip()
                    if txt:
                        parts.append(txt)
                if shape.has_table:
                    for row in shape.table.rows:
                        row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if row_cells:
                            parts.append(" | ".join(row_cells))
            slide_text = "\n".join(parts).strip()
            ref = f"Slide {idx}"
            sections.append((ref, slide_text if slide_text else "(No extractable text on this slide)"))
            if slide_text:
                units.append((ref, slide_text))

        if not units:
            return _empty_result(
                filename,
                "PPTX",
                "warning",
                f"No extractable text was found in '{filename}'.",
            )

        return {
            "filename": filename,
            "file_type": "PPTX",
            "status": "ok",
            "message": f"Extracted text from {len(sections)} slide(s).",
            "sections": sections,
            "units": units,
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (BadZipFile, Exception) as exc:
        return _empty_result(
            filename,
            "PPTX",
            "error",
            f"Could not read PowerPoint file '{filename}': {exc}",
        )


def _extract_csv(filename: str, data_bytes: bytes) -> dict[str, object]:
    try:
        raw_df = pd.read_csv(BytesIO(data_bytes), low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, Exception) as exc:
        return _empty_result(filename, "CSV", "error", f"Could not parse CSV '{filename}': {exc}")

    preview_df = raw_df.head(50)
    try:
        load_interactions(BytesIO(data_bytes))
        return {
            "filename": filename,
            "file_type": "CSV",
            "status": "ok",
            "message": f"Loaded interaction CSV ({len(raw_df):,} row(s), {len(raw_df.columns)} column(s)).",
            "sections": [],
            "units": [],
            "preview_df": preview_df,
            "is_interaction_csv": True,
            "interaction_note": "",
        }
    except ValueError as exc:
        return {
            "filename": filename,
            "file_type": "CSV",
            "status": "warning",
            "message": (
                f"Previewing '{filename}' ({len(raw_df):,} row(s), {len(raw_df.columns)} column(s)). "
                "This CSV is not a student-item interaction log, so the built-in demo model remains active."
            ),
            "sections": [],
            "units": [],
            "preview_df": preview_df,
            "is_interaction_csv": False,
            "interaction_note": str(exc),
        }


def extract_document_preview(filename: str, data_bytes: bytes) -> dict[str, object]:
    """Extract a readable preview (and check CSV interaction compatibility) for an uploaded file."""
    ext = Path(filename).suffix.lower()
    if len(data_bytes) == 0:
        return _empty_result(
            filename,
            ext.lstrip(".").upper() or "UNKNOWN",
            "error",
            f"'{filename}' is empty (0 bytes).",
        )

    if ext == ".csv":
        return _extract_csv(filename, data_bytes)
    if ext == ".pdf":
        return _extract_pdf(filename, data_bytes)
    if ext == ".docx":
        return _extract_docx(filename, data_bytes)
    if ext == ".pptx":
        return _extract_pptx(filename, data_bytes)
    if ext in {".doc", ".ppt"}:
        target_ext = f"{ext}x"
        return _empty_result(
            filename,
            ext.lstrip(".").upper(),
            "warning",
            (
                f"Legacy {ext} files cannot be extracted directly. "
                f"Please convert '{filename}' to {target_ext} and re-upload to preview or practice from its contents."
            ),
        )

    return _empty_result(
        filename,
        ext.lstrip(".").upper() or "UNSUPPORTED",
        "error",
        (
            f"Unsupported file type '{ext or 'none'}'. "
            "Supported types: .csv, .pdf, .docx, .pptx (plus .doc/.ppt with conversion notice)."
        ),
    )
