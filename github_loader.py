"""GitHub repository document fetcher module."""

import os
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional

from langchain_core.documents import Document

import config

# File extensions grouped by category
DOC_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".rst", ".csv"}
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php", ".swift",
    ".kt", ".scala", ".r", ".sql", ".sh", ".bat", ".ps1",
    ".html", ".css", ".scss", ".yaml", ".yml", ".json", ".toml",
    ".xml", ".ini", ".cfg", ".env", ".dockerfile",
}
ALL_EXTENSIONS = DOC_EXTENSIONS | CODE_EXTENSIONS


def parse_github_url(url: str) -> tuple:
    """Parse a GitHub URL into owner, repo, branch, and subpath.

    Supports formats:
      - https://github.com/owner/repo
      - https://github.com/owner/repo/tree/branch/path
      - owner/repo
    """
    url = url.strip().rstrip("/")

    match = re.match(
        r"https?://github\.com/([^/]+)/([^/]+)(?:/tree/([^/]+)(?:/(.+))?)?", url
    )
    if match:
        owner, repo, branch, path = match.groups()
        repo = repo.replace(".git", "")
        return owner, repo, branch, path

    match = re.match(r"^([^/]+)/([^/]+)$", url)
    if match:
        return match.group(1), match.group(2), None, None

    raise ValueError(
        f"Invalid GitHub URL: {url}. "
        "Use format: https://github.com/owner/repo or owner/repo"
    )


def fetch_repo_files(
    repo_url: str,
    include_code: bool = False,
    github_token: Optional[str] = None,
    max_file_size_kb: int = 10240,
    max_files: int = 100,
) -> tuple:
    """Fetch documents from a GitHub repo using shallow git clone (no rate limits).

    Args:
        repo_url: GitHub repository URL or owner/repo string.
        include_code: If True, also fetch code files. Otherwise only doc files.
        github_token: Optional GitHub personal access token for private repos.
        max_file_size_kb: Skip files larger than this (in KB).
        max_files: Maximum number of files to process.
    """
    owner, repo_name, branch, subpath = parse_github_url(repo_url)

    clone_url = f"https://github.com/{owner}/{repo_name}.git"
    if github_token:
        clone_url = f"https://{github_token}@github.com/{owner}/{repo_name}.git"

    # Shallow clone into a temp directory
    tmp_dir = tempfile.mkdtemp(prefix="rag_github_")

    try:
        # Ensure git is in PATH
        git_exe = r"C:\Program Files\Git\cmd\git.exe"
        git_path = r"C:\Program Files\Git\cmd"
        env = os.environ.copy()
        if git_path not in env.get("PATH", ""):
            env["PATH"] = git_path + ";" + env.get("PATH", "")

        # Use full path to git.exe to avoid WinError 2
        if os.path.exists(git_exe):
            git_cmd = git_exe
        else:
            git_cmd = "git"

        cmd = [git_cmd, "clone", "--depth", "1"]
        if branch:
            cmd += ["--branch", branch]
        cmd += [clone_url, tmp_dir]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, env=env
        )
        if result.returncode != 0:
            raise ValueError(
                f"Failed to clone repo: {result.stderr.strip()}"
            )

        allowed_extensions = ALL_EXTENSIONS if include_code else DOC_EXTENSIONS
        documents = []
        fetched_files = []
        binary_files_saved = []

        # Walk the cloned directory
        scan_dir = os.path.join(tmp_dir, subpath) if subpath else tmp_dir

        for root, dirs, files in os.walk(scan_dir):
            # Skip .git directory
            dirs[:] = [d for d in dirs if d != ".git"]

            for filename in files:
                if len(fetched_files) >= max_files:
                    break

                ext = os.path.splitext(filename)[1].lower()
                if ext not in allowed_extensions:
                    continue

                file_path = os.path.join(root, filename)
                file_size = os.path.getsize(file_path)
                if file_size > max_file_size_kb * 1024:
                    continue

                rel_path = os.path.relpath(file_path, tmp_dir)

                # Binary files — copy to documents/ for document_loader
                if ext in {".pdf", ".docx", ".doc"}:
                    dest = os.path.join(config.DOCUMENTS_DIR, filename)
                    shutil.copy2(file_path, dest)
                    fetched_files.append(rel_path)
                    binary_files_saved.append(dest)
                    continue

                # Text files — read directly
                try:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()

                    if content.strip():
                        doc = Document(
                            page_content=content,
                            metadata={
                                "source": rel_path,
                                "repo": f"{owner}/{repo_name}",
                                "branch": branch or "main",
                                "file_type": ext,
                            },
                        )
                        documents.append(doc)
                        fetched_files.append(rel_path)
                except Exception:
                    continue

            if len(fetched_files) >= max_files:
                break

        return documents, fetched_files, binary_files_saved

    finally:
        # Clean up temp directory
        shutil.rmtree(tmp_dir, ignore_errors=True)
