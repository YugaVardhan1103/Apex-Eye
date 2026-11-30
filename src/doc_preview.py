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


def _extract_pdf(filename: str, data_bytes: bytes) -> dict[str, object]:
    try:
        reader = PdfReader(BytesIO(data_bytes))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    return {
                        "filename": filename,
                        "file_type": "PDF",
                        "status": "error",
                        "message": f"'{filename}' is encrypted or password-protected and cannot be previewed.",
                        "sections": [],
                        "preview_df": None,
                        "is_interaction_csv": False,
                        "interaction_note": "",
                    }
            except Exception:
                return {
                    "filename": filename,
                    "file_type": "PDF",
                    "status": "error",
                    "message": f"'{filename}' is encrypted or password-protected and cannot be previewed.",
                    "sections": [],
                    "preview_df": None,
                    "is_interaction_csv": False,
                    "interaction_note": "",
                }

        if len(reader.pages) == 0:
            return {
                "filename": filename,
                "file_type": "PDF",
                "status": "warning",
                "message": f"'{filename}' contains 0 pages.",
                "sections": [],
                "preview_df": None,
                "is_interaction_csv": False,
                "interaction_note": "",
            }

        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            sections.append((f"Page {idx}", text if text else "(No extractable text on this page)"))

        if all(text == "(No extractable text on this page)" for _, text in sections):
            return {
                "filename": filename,
                "file_type": "PDF",
                "status": "warning",
                "message": f"No extractable text was found in '{filename}' (it may be scanned or image-only).",
                "sections": [],
                "preview_df": None,
                "is_interaction_csv": False,
                "interaction_note": "",
            }

        return {
            "filename": filename,
            "file_type": "PDF",
            "status": "ok",
            "message": f"Extracted text from {len(sections)} page(s).",
            "sections": sections,
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (PdfReadError, Exception) as exc:
        return {
            "filename": filename,
            "file_type": "PDF",
            "status": "error",
            "message": f"Could not read PDF '{filename}': {exc}",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }


def _extract_docx(filename: str, data_bytes: bytes) -> dict[str, object]:
    if data_bytes.startswith(_OLE2_MAGIC):
        return {
            "filename": filename,
            "file_type": "DOCX",
            "status": "error",
            "message": f"'{filename}' appears to be encrypted or in legacy binary format and cannot be read as .docx.",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    try:
        doc = Document(BytesIO(data_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if not paragraphs:
            return {
                "filename": filename,
                "file_type": "DOCX",
                "status": "warning",
                "message": f"No paragraph text was found in '{filename}'.",
                "sections": [],
                "preview_df": None,
                "is_interaction_csv": False,
                "interaction_note": "",
            }
        return {
            "filename": filename,
            "file_type": "DOCX",
            "status": "ok",
            "message": f"Extracted {len(paragraphs)} non-empty paragraph(s).",
            "sections": [("Document Paragraphs", "\n\n".join(paragraphs))],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (BadZipFile, Exception) as exc:
        return {
            "filename": filename,
            "file_type": "DOCX",
            "status": "error",
            "message": f"Could not read Word document '{filename}': {exc}",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }


def _extract_pptx(filename: str, data_bytes: bytes) -> dict[str, object]:
    if data_bytes.startswith(_OLE2_MAGIC):
        return {
            "filename": filename,
            "file_type": "PPTX",
            "status": "error",
            "message": f"'{filename}' appears to be encrypted or in legacy binary format and cannot be read as .pptx.",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    try:
        prs = Presentation(BytesIO(data_bytes))
        if len(prs.slides) == 0:
            return {
                "filename": filename,
                "file_type": "PPTX",
                "status": "warning",
                "message": f"'{filename}' contains 0 slides.",
                "sections": [],
                "preview_df": None,
                "is_interaction_csv": False,
                "interaction_note": "",
            }

        sections: list[tuple[str, str]] = []
        has_any_text = False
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
            if slide_text:
                has_any_text = True
            sections.append((f"Slide {idx}", slide_text if slide_text else "(No extractable text on this slide)"))

        if not has_any_text:
            return {
                "filename": filename,
                "file_type": "PPTX",
                "status": "warning",
                "message": f"No extractable text was found in '{filename}'.",
                "sections": [],
                "preview_df": None,
                "is_interaction_csv": False,
                "interaction_note": "",
            }

        return {
            "filename": filename,
            "file_type": "PPTX",
            "status": "ok",
            "message": f"Extracted text from {len(sections)} slide(s).",
            "sections": sections,
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }
    except (BadZipFile, Exception) as exc:
        return {
            "filename": filename,
            "file_type": "PPTX",
            "status": "error",
            "message": f"Could not read PowerPoint file '{filename}': {exc}",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }


def _extract_csv(filename: str, data_bytes: bytes) -> dict[str, object]:
    try:
        raw_df = pd.read_csv(BytesIO(data_bytes), low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, Exception) as exc:
        return {
            "filename": filename,
            "file_type": "CSV",
            "status": "error",
            "message": f"Could not parse CSV '{filename}': {exc}",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }

    preview_df = raw_df.head(50)
    try:
        load_interactions(BytesIO(data_bytes))
        return {
            "filename": filename,
            "file_type": "CSV",
            "status": "ok",
            "message": f"Loaded interaction CSV ({len(raw_df):,} row(s), {len(raw_df.columns)} column(s)).",
            "sections": [],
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
            "preview_df": preview_df,
            "is_interaction_csv": False,
            "interaction_note": str(exc),
        }


def extract_document_preview(filename: str, data_bytes: bytes) -> dict[str, object]:
    """Extract a readable preview (and check CSV interaction compatibility) for an uploaded file."""
    ext = Path(filename).suffix.lower()
    if len(data_bytes) == 0:
        return {
            "filename": filename,
            "file_type": ext.lstrip(".").upper() or "UNKNOWN",
            "status": "error",
            "message": f"'{filename}' is empty (0 bytes).",
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }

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
        return {
            "filename": filename,
            "file_type": ext.lstrip(".").upper(),
            "status": "warning",
            "message": (
                f"Legacy {ext} files cannot be extracted directly. "
                f"Please convert '{filename}' to {target_ext} and re-upload to preview its contents."
            ),
            "sections": [],
            "preview_df": None,
            "is_interaction_csv": False,
            "interaction_note": "",
        }

    return {
        "filename": filename,
        "file_type": ext.lstrip(".").upper() or "UNSUPPORTED",
        "status": "error",
        "message": (
            f"Unsupported file type '{ext or 'none'}'. "
            "Supported types: .csv, .pdf, .docx, .pptx (plus .doc/.ppt with conversion notice)."
        ),
        "sections": [],
        "preview_df": None,
        "is_interaction_csv": False,
        "interaction_note": "",
    }
