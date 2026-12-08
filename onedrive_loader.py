"""OneDrive shared link document fetcher module."""

import os
import re
import requests
import tempfile
from typing import List, Tuple, Optional
from urllib.parse import urlparse, unquote

from langchain_core.documents import Document

import config

# Supported file extensions for download
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".pptx", ".xlsx", ".csv", ".md"}


def parse_onedrive_share_link(url: str) -> dict:
    """Parse a OneDrive/SharePoint URL and determine the download strategy.

    Returns a dict with:
      - "type": "file" or "library"
      - "download_url": direct URL for file downloads
      - "site_url": base SharePoint site URL (for library)
      - "library_path": relative path to the document library (for library)
    """
    url = url.strip()

    # Detect SharePoint document library view URLs
    if "/Forms/AllItems.aspx" in url or "/Forms/AllItems" in url:
        # Extract site URL and library path
        # e.g. https://org.sharepoint.com/teams/Team/Shared%20Documents/Forms/AllItems.aspx
        match = re.match(
            r"(https://[^/]+\.sharepoint\.com/[^/]+/[^/]+)/([^/]+)",
            url
        )
        if match:
            site_url = match.group(1)
            library_name = match.group(2).replace("%20", " ")
            return {
                "type": "library",
                "site_url": site_url,
                "library_name": library_name,
                "original_url": url,
            }
        raise ValueError(
            "Could not parse SharePoint library URL. "
            "Please check the URL format."
        )

    # Detect folder share links
    if re.search(r"sharepoint\.com/:\w:/", url):
        file_type_code = re.search(r"/:(\w):/", url)
        if file_type_code and file_type_code.group(1) == "f":
            raise ValueError(
                "This is a shared folder link. Please share a specific file instead.\n"
                "Right-click the file → 'Share' or 'Copy link'."
            )
        # Single file share link - use download=1 trick
        separator = "&" if "?" in url else "?"
        return {
            "type": "file",
            "download_url": url + separator + "download=1",
        }

    # For 1drv.ms and onedrive.live.com links
    if "1drv.ms" in url or "onedrive.live.com" in url:
        import base64
        encoded = base64.urlsafe_b64encode(url.encode()).decode()
        encoded = "u!" + encoded.rstrip("=")
        return {
            "type": "file",
            "download_url": f"https://api.onedrive.com/v1.0/shares/{encoded}/root/content",
        }

    raise ValueError(
        "Invalid OneDrive URL. Please provide a valid OneDrive or SharePoint link.\n"
        "Supported:\n"
        "  - SharePoint library: https://org.sharepoint.com/teams/Team/Shared%20Documents/Forms/AllItems.aspx\n"
        "  - File share link: https://org.sharepoint.com/:b:/s/team/ExYz...\n"
        "  - OneDrive link: https://1drv.ms/..."
    )


def _guess_filename_from_response(response: requests.Response, url: str) -> str:
    """Try to extract filename from response headers or URL."""
    # Check Content-Disposition header
    content_disp = response.headers.get("Content-Disposition", "")
    if "filename" in content_disp:
        match = re.search(r'filename[*]?=["\']?(?:UTF-8\'\')?([^"\';\s]+)', content_disp)
        if match:
            return unquote(match.group(1))

    # Try to get from URL path
    parsed = urlparse(response.url or url)
    path = unquote(parsed.path)
    if path:
        basename = os.path.basename(path)
        if "." in basename:
            return basename

    # Check content type for extension
    content_type = response.headers.get("Content-Type", "")
    ext_map = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/msword": ".doc",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "text/plain": ".txt",
        "text/csv": ".csv",
        "text/markdown": ".md",
    }

    for mime, ext in ext_map.items():
        if mime in content_type:
            return f"onedrive_document{ext}"

    return "onedrive_document.pdf"


def fetch_onedrive_file(
    share_url: str,
    max_file_size_mb: int = 50,
) -> Tuple[List[Document], List[str], List[str]]:
    """Fetch document(s) from a OneDrive/SharePoint sharing link or library URL.

    Args:
        share_url: OneDrive/SharePoint sharing link or library URL.
        max_file_size_mb: Maximum file size to download (in MB).

    Returns:
        Tuple of (text_documents, fetched_file_names, binary_files_saved_paths)
    """
    parsed = parse_onedrive_share_link(share_url)

    if parsed["type"] == "library":
        return _fetch_sharepoint_library(parsed, max_file_size_mb)
    else:
        return _fetch_single_file(parsed["download_url"], share_url, max_file_size_mb)


def _fetch_sharepoint_library(
    parsed: dict, max_file_size_mb: int
) -> Tuple[List[Document], List[str], List[str]]:
    """Fetch files from a SharePoint document library using REST API."""
    site_url = parsed["site_url"]
    library_name = parsed["library_name"]

    # SharePoint REST API to list files in the library
    api_url = (
        f"{site_url}/_api/web/GetFolderByServerRelativeUrl('{library_name}')/Files"
    )

    headers = {
        "Accept": "application/json;odata=verbose",
    }

    try:
        response = requests.get(api_url, headers=headers, timeout=30)
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Network error connecting to SharePoint: {e}")

    # If REST API fails (auth required), try alternative approach
    if response.status_code in (401, 403):
        raise ValueError(
            "SharePoint requires authentication to access this library.\n\n"
            "Options:\n"
            "1. Share individual files with 'Anyone with the link' permission\n"
            "2. Download files manually and upload them using '📤 Upload Files' tab\n\n"
            "To get a file sharing link:\n"
            "  → Right-click file → Share → Copy link (set 'Anyone with the link')"
        )

    if response.status_code != 200:
        # Try the alternative: direct folder listing via web
        raise ValueError(
            f"Cannot access SharePoint library (HTTP {response.status_code}).\n\n"
            "This library may require authentication. Please try:\n"
            "1. Share individual files with 'Anyone with the link' access\n"
            "2. Or download files manually and use the '📤 Upload Files' tab"
        )

    documents = []
    fetched_files = []
    binary_files_saved = []

    try:
        data = response.json()
        files = data.get("d", {}).get("results", [])
    except (ValueError, KeyError):
        raise ValueError("Unexpected response from SharePoint API.")

    if not files:
        raise ValueError("No files found in the document library.")

    for file_info in files:
        filename = file_info.get("Name", "")
        ext = os.path.splitext(filename)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            continue

        file_size = file_info.get("Length", 0)
        if int(file_size) > max_file_size_mb * 1024 * 1024:
            continue

        # Download the file
        file_url = file_info.get("__metadata", {}).get("uri", "")
        download_url = f"{file_url}/$value" if file_url else None

        if not download_url:
            server_relative_url = file_info.get("ServerRelativeUrl", "")
            if server_relative_url:
                download_url = f"{site_url}/_api/web/GetFileByServerRelativeUrl('{server_relative_url}')/$value"

        if not download_url:
            continue

        try:
            file_response = requests.get(download_url, timeout=60, stream=True)
            file_response.raise_for_status()
        except Exception:
            continue

        # Save to documents directory
        dest_path = os.path.join(config.DOCUMENTS_DIR, filename)
        base, extension = os.path.splitext(dest_path)
        counter = 1
        while os.path.exists(dest_path):
            dest_path = f"{base}_{counter}{extension}"
            counter += 1

        with open(dest_path, "wb") as f:
            for chunk in file_response.iter_content(chunk_size=8192):
                f.write(chunk)

        fetched_files.append(filename)

        if ext in {".txt", ".md", ".csv"}:
            try:
                with open(dest_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                if content.strip():
                    doc = Document(
                        page_content=content,
                        metadata={
                            "source": filename,
                            "origin": "sharepoint",
                            "library": parsed.get("library_name", ""),
                            "file_type": ext,
                        },
                    )
                    documents.append(doc)
            except Exception:
                binary_files_saved.append(dest_path)
        else:
            binary_files_saved.append(dest_path)

    if not fetched_files:
        raise ValueError(
            "Could not download any files from the library.\n\n"
            "The library likely requires authentication. Please:\n"
            "1. Download files manually from SharePoint\n"
            "2. Use the '📤 Upload Files' tab to upload them here"
        )

    return documents, fetched_files, binary_files_saved


def _fetch_single_file(
    download_url: str, share_url: str, max_file_size_mb: int
) -> Tuple[List[Document], List[str], List[str]]:
    """Download a single file from a direct download URL."""
    documents = []
    fetched_files = []
    binary_files_saved = []

    # Download the file
    try:
        response = requests.get(download_url, allow_redirects=True, timeout=60, stream=True)
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        if response.status_code == 403:
            raise ValueError(
                "Access denied. Make sure the OneDrive link has 'Anyone with the link' permission."
            )
        elif response.status_code == 404:
            raise ValueError("File not found. The link may have expired or been removed.")
        else:
            raise ValueError(f"Failed to download file: {e}")
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Network error while downloading: {e}")

    # Check file size
    content_length = response.headers.get("Content-Length")
    if content_length and int(content_length) > max_file_size_mb * 1024 * 1024:
        raise ValueError(f"File too large (>{max_file_size_mb}MB). Skipping.")

    # Determine filename
    filename = _guess_filename_from_response(response, share_url)
    ext = os.path.splitext(filename)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Save to documents directory
    dest_path = os.path.join(config.DOCUMENTS_DIR, filename)

    # Avoid overwriting - add number suffix if file exists
    base, extension = os.path.splitext(dest_path)
    counter = 1
    while os.path.exists(dest_path):
        dest_path = f"{base}_{counter}{extension}"
        counter += 1

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    fetched_files.append(filename)

    # Text files can be read directly
    if ext in {".txt", ".md", ".csv"}:
        try:
            with open(dest_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            if content.strip():
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": filename,
                        "origin": "onedrive",
                        "share_url": share_url,
                        "file_type": ext,
                    },
                )
                documents.append(doc)
        except Exception:
            # Fall back to binary processing
            binary_files_saved.append(dest_path)
    else:
        # Binary files (PDF, DOCX, PPTX) - let document_loader handle them
        binary_files_saved.append(dest_path)

    return documents, fetched_files, binary_files_saved
