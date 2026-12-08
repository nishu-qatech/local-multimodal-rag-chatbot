"""Enhanced PDF loader that extracts text, tables, and image (OCR) content.

Standard PDF text extraction loses the information locked inside tables,
diagrams and scanned/embedded images. This loader uses PyMuPDF (fitz) to pull:

  * plain page text            -> content_type = "text"
  * tables (as markdown)       -> content_type = "table"
  * text inside images (OCR)   -> content_type = "image"

Each returned ``Document`` keeps ``source`` (basename) and ``page`` (0-based)
metadata so the existing citation logic keeps working unchanged.
"""

import os
from typing import List

import fitz  # PyMuPDF
from langchain_core.documents import Document

import config


# Lazily-created singleton OCR reader (easyocr is heavy to construct).
_OCR_READER = None
_OCR_UNAVAILABLE = False


def _get_ocr_reader():
    """Return a cached easyocr reader, or None if OCR is unavailable."""
    global _OCR_READER, _OCR_UNAVAILABLE
    if _OCR_UNAVAILABLE:
        return None
    if _OCR_READER is not None:
        return _OCR_READER
    try:
        import easyocr  # noqa: WPS433 (optional dependency)

        _OCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[enhanced_pdf_loader] OCR disabled ({exc}).")
        _OCR_UNAVAILABLE = True
        _OCR_READER = None
    return _OCR_READER


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run OCR on raw image bytes and return the recognised text."""
    reader = _get_ocr_reader()
    if reader is None:
        return ""
    try:
        import numpy as np
        from PIL import Image
        import io

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        lines = reader.readtext(np.array(img), detail=0, paragraph=True)
        return "\n".join(line.strip() for line in lines if line and line.strip())
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[enhanced_pdf_loader] OCR failed on an image: {exc}")
        return ""


def load_pdf_enhanced(file_path: str, enable_ocr: bool = None) -> List[Document]:
    """Load a PDF into text, table, and (optionally) OCR'd image Documents."""
    if enable_ocr is None:
        enable_ocr = getattr(config, "ENABLE_IMAGE_OCR", False)

    source = os.path.basename(file_path)
    min_dim = getattr(config, "OCR_MIN_IMAGE_SIZE", 120)

    documents: List[Document] = []

    try:
        doc = fitz.open(file_path)
    except Exception as exc:
        print(f"[enhanced_pdf_loader] Could not open {file_path}: {exc}")
        return []

    try:
        for page_index, page in enumerate(doc):
            # --- 1. Plain text ---
            text = page.get_text("text").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": source,
                            "page": page_index,
                            "content_type": "text",
                        },
                    )
                )

            # --- 2. Tables (rendered as markdown) ---
            try:
                tables = page.find_tables().tables
            except Exception:
                tables = []
            for t_idx, table in enumerate(tables):
                try:
                    md = table.to_markdown().strip()
                except Exception:
                    md = ""
                if md and md.replace("|", "").replace("-", "").strip():
                    documents.append(
                        Document(
                            page_content=(
                                f"[TABLE {t_idx + 1} on page {page_index + 1} "
                                f"of {source}]\n{md}"
                            ),
                            metadata={
                                "source": source,
                                "page": page_index,
                                "content_type": "table",
                            },
                        )
                    )

            # --- 3. Images / diagrams (OCR) ---
            if enable_ocr:
                for img in page.get_images(full=True):
                    xref = img[0]
                    try:
                        base = doc.extract_image(xref)
                    except Exception:
                        continue
                    if base.get("width", 0) < min_dim or base.get("height", 0) < min_dim:
                        continue  # skip small logos / decorative icons
                    ocr_text = _ocr_image_bytes(base.get("image", b""))
                    if ocr_text and len(ocr_text) > 15:
                        documents.append(
                            Document(
                                page_content=(
                                    f"[IMAGE/DIAGRAM on page {page_index + 1} "
                                    f"of {source}]\n{ocr_text}"
                                ),
                                metadata={
                                    "source": source,
                                    "page": page_index,
                                    "content_type": "image",
                                },
                            )
                        )
    finally:
        doc.close()

    return documents
