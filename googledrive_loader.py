"""Google Drive shared link document fetcher module."""

import os
import re
import requests
from typing import List, Tuple
from urllib.parse import urlparse

from langchain_core.documents import Document

import config

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".pptx", ".txt", ".csv", ".md", ".xlsx"}


def parse_google_drive_url(url: str) -> dict:
    """Parse a Google Drive sharing URL and extract file/folder ID.

    Supports formats:
      - https://drive.google.com/file/d/FILE_ID/view?usp=sharing
      - https://drive.google.com/open?id=FILE_ID
      - https://docs.google.com/document/d/DOC_ID/edit
      - https://docs.google.com/spreadsheets/d/SHEET_ID/edit
      - https://docs.google.com/presentation/d/PRES_ID/edit
      - https://drive.google.com/drive/folders/FOLDER_ID
    """
    url = url.strip()

    # Folder link
    folder_match = re.search(r"drive\.google\.com/drive/folders/([a-zA-Z0-9_-]+)", url)
    if folder_match:
        raise ValueError(
            "This is a Google Drive folder link.\n\n"
            "Please share individual files instead:\n"
            "1. Right-click the file in Google Drive\n"
            "2. Click 'Share' → 'Anyone with the link'\n"
            "3. Copy the link and paste it here"
        )

    # Google Docs/Sheets/Slides (export as PDF)
    docs_match = re.search(
        r"docs\.google\.com/(document|spreadsheets|presentation)/d/([a-zA-Z0-9_-]+)", url
    )
    if docs_match:
        doc_type = docs_match.group(1)
        file_id = docs_match.group(2)
        # Export URL for Google Docs/Sheets/Slides
        export_formats = {
            "document": "application/pdf",
            "spreadsheets": "application/pdf",
            "presentation": "application/pdf",
        }
        mime = export_formats[doc_type]
        export_url = f"https://docs.google.com/{doc_type}/d/{file_id}/export?format=pdf"
        return {
            "type": "export",
            "file_id": file_id,
            "download_url": export_url,
            "doc_type": doc_type,
            "filename": f"google_{doc_type}_{file_id[:8]}.pdf",
        }

    # Direct file link: /file/d/ID/view
    file_match = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if file_match:
        file_id = file_match.group(1)
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        return {
            "type": "file",
            "file_id": file_id,
            "download_url": download_url,
        }

    # open?id=ID format
    open_match = re.search(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)", url)
    if open_match:
        file_id = open_match.group(1)
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        return {
            "type": "file",
            "file_id": file_id,
            "download_url": download_url,
        }

    # Try to extract any ID parameter
    id_match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if id_match:
        file_id = id_match.group(1)
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        return {
            "type": "file",
            "file_id": file_id,
            "download_url": download_url,
        }

    raise ValueError(
        "Invalid Google Drive URL.\n\n"
        "Supported formats:\n"
        "  - https://drive.google.com/file/d/FILE_ID/view\n"
        "  - https://docs.google.com/document/d/DOC_ID/edit\n"
        "  - https://drive.google.com/open?id=FILE_ID"
    )


def _guess_filename_from_response(response: requests.Response, file_id: str) -> str:
    """Extract filename from response headers."""
    content_disp = response.headers.get("Content-Disposition", "")
    if "filename" in content_disp:
        # Try filename*=UTF-8'' format
        match = re.search(r"filename\*=UTF-8''(.+?)(?:;|$)", content_disp)
        if match:
            from urllib.parse import unquote
            return unquote(match.group(1).strip())
        # Try filename="..." format
        match = re.search(r'filename="?([^";\n]+)"?', content_disp)
        if match:
            return match.group(1).strip()

    # Fallback based on content type
    content_type = response.headers.get("Content-Type", "")
    ext_map = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "text/plain": ".txt",
        "text/csv": ".csv",
    }
    for mime, ext in ext_map.items():
        if mime in content_type:
            return f"gdrive_{file_id[:8]}{ext}"

    return f"gdrive_{file_id[:8]}.pdf"


def _handle_large_file_warning(session: requests.Session, response: requests.Response, file_id: str) -> requests.Response:
    """Handle Google Drive's virus scan warning for large files."""
    # Google shows a confirmation page for large files
    if b"download_warning" in response.content or b"confirm=" in response.content:
        # Extract confirm token
        confirm_match = re.search(r"confirm=([a-zA-Z0-9_-]+)", response.text)
        if confirm_match:
            confirm_token = confirm_match.group(1)
            download_url = f"https://drive.google.com/uc?export=download&confirm={confirm_token}&id={file_id}"
            response = session.get(download_url, stream=True, timeout=60)
            response.raise_for_status()
    return response


def fetch_google_drive_file(
    share_url: str,
    max_file_size_mb: int = 50,
) -> Tuple[List[Document], List[str], List[str]]:
    """Fetch a document from a Google Drive sharing link.

    Args:
        share_url: Google Drive sharing link.
        max_file_size_mb: Maximum file size to download (in MB).

    Returns:
        Tuple of (text_documents, fetched_file_names, binary_files_saved_paths)
    """
    parsed = parse_google_drive_url(share_url)
    download_url = parsed["download_url"]
    file_id = parsed["file_id"]

    documents = []
    fetched_files = []
    binary_files_saved = []

    session = requests.Session()

    try:
        response = session.get(download_url, stream=True, timeout=60, allow_redirects=True)
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        if response.status_code == 403:
            raise ValueError(
                "Access denied. Make sure the file sharing is set to 'Anyone with the link'."
            )
        elif response.status_code == 404:
            raise ValueError("File not found. The link may be invalid or the file was deleted.")
        else:
            raise ValueError(f"Failed to download from Google Drive: {e}")
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Network error: {e}")

    # Handle large file virus scan warning
    if parsed["type"] == "file":
        response = _handle_large_file_warning(session, response, file_id)

    # Get filename
    if "filename" in parsed:
        filename = parsed["filename"]
    else:
        filename = _guess_filename_from_response(response, file_id)

    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Check size
    content_length = response.headers.get("Content-Length")
    if content_length and int(content_length) > max_file_size_mb * 1024 * 1024:
        raise ValueError(f"File too large (>{max_file_size_mb}MB).")

    # Save to documents directory
    dest_path = os.path.join(config.DOCUMENTS_DIR, filename)
    base, extension = os.path.splitext(dest_path)
    counter = 1
    while os.path.exists(dest_path):
        dest_path = f"{base}_{counter}{extension}"
        counter += 1

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    fetched_files.append(filename)

    # Text files - read directly
    if ext in {".txt", ".md", ".csv"}:
        try:
            with open(dest_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            if content.strip():
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": filename,
                        "origin": "google_drive",
                        "file_id": file_id,
                        "file_type": ext,
                    },
                )
                documents.append(doc)
        except Exception:
            binary_files_saved.append(dest_path)
    else:
        binary_files_saved.append(dest_path)

    return documents, fetched_files, binary_files_saved
