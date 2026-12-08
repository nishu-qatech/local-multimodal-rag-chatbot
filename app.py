"""Streamlit RAG Document Search Chatbot."""

import os
import re
import shutil
import urllib.parse
import streamlit as st

from document_loader import (
    load_single_document,
    split_documents,
    load_documents,
    SUPPORTED_EXTENSIONS,
)
from vectorstore_manager import (
    create_vectorstore,
    load_vectorstore,
    add_documents_to_vectorstore,
)
from rag_chain import create_rag_chain, query_documents
from github_loader import fetch_repo_files
from onedrive_loader import fetch_onedrive_file
from googledrive_loader import fetch_google_drive_file
import config


st.set_page_config(
    page_title="RAG Based Document Search Engine",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG Based Document Search Engine")
st.markdown("Upload documents or fetch from GitHub / OneDrive / Google Drive and ask questions about their content.")


# --- Session State Initialization ---
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_vectorstore()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = []

if "storage_indexed" not in st.session_state:
    st.session_state.storage_indexed = False


def _add_to_vectorstore(chunks):
    """Helper to add chunks to the vector store."""
    if not chunks:
        return False
    if st.session_state.vectorstore:
        st.session_state.vectorstore = add_documents_to_vectorstore(
            st.session_state.vectorstore, chunks
        )
    else:
        st.session_state.vectorstore = create_vectorstore(chunks)
    return True


def list_storage_files():
    """Return supported document files currently in the storage folder."""
    if not os.path.exists(config.DOCUMENTS_DIR):
        return []
    files = []
    for fname in sorted(os.listdir(config.DOCUMENTS_DIR)):
        fpath = os.path.join(config.DOCUMENTS_DIR, fname)
        ext = os.path.splitext(fname)[1].lower()
        if os.path.isfile(fpath) and ext in SUPPORTED_EXTENSIONS:
            files.append(fname)
    return files


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def ensure_static_copy(filename):
    """Copy a source document into ./static so it can be served/linked.

    Returns the URL path (``app/static/<file>``) or None if unavailable.
    Streamlit serves ./static at the /app/static/ URL when static serving is
    enabled (see .streamlit/config.toml).
    """
    if not filename:
        return None
    src = os.path.join(config.DOCUMENTS_DIR, filename)
    if not os.path.isfile(src):
        return None
    try:
        os.makedirs(STATIC_DIR, exist_ok=True)
        dst = os.path.join(STATIC_DIR, filename)
        if (not os.path.exists(dst)) or (
            os.path.getmtime(dst) < os.path.getmtime(src)
        ):
            shutil.copy2(src, dst)
    except Exception:
        return None
    return "app/static/" + urllib.parse.quote(filename)


def render_sources_markdown(sources_detail):
    """Build a markdown string of clickable hyperlinks to source documents."""
    if not sources_detail:
        return ""
    icons = {"table": "📊", "image": "🖼️", "text": "📄"}
    parts = []
    for s in sources_detail:
        name = s.get("name", "Unknown")
        page = s.get("page")
        icon = icons.get(s.get("content_type", "text"), "📄")
        label = name if not page else f"{name} (p.{page})"
        url = ensure_static_copy(name)
        if url:
            link = url if not page else f"{url}#page={page}"
            parts.append(f"{icon} [{label}]({link})")
        else:
            parts.append(f"{icon} {label}")
    return "**📚 Sources:** " + " &nbsp;•&nbsp; ".join(parts)


IMAGE_CACHE_DIR = os.path.join(STATIC_DIR, "img_cache")


def extract_page_images(source, page_1based, min_dim=None):
    """Return file paths to the images embedded on a given PDF page.

    Images are rendered/cached under ``static/img_cache`` so they can be shown
    inline with ``st.image``. If the page has no extractable embedded images,
    a rendered thumbnail of the whole page is returned as a fallback so the
    user still sees the diagram/figure. Results are cached on disk.
    """
    if not source or not page_1based:
        return []
    if not source.lower().endswith(".pdf"):
        return []
    src = os.path.join(config.DOCUMENTS_DIR, source)
    if not os.path.isfile(src):
        return []
    if min_dim is None:
        min_dim = getattr(config, "OCR_MIN_IMAGE_SIZE", 120)

    page_index = page_1based - 1
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", source)
    try:
        os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)
        import fitz  # PyMuPDF (already a dependency)

        doc = fitz.open(src)
        try:
            if page_index < 0 or page_index >= doc.page_count:
                return []
            page = doc[page_index]

            paths = []
            for img in page.get_images(full=True):
                xref = img[0]
                try:
                    base = doc.extract_image(xref)
                except Exception:
                    continue
                if base.get("width", 0) < min_dim or base.get("height", 0) < min_dim:
                    continue  # skip small logos / decorative icons
                ext = base.get("ext", "png")
                out = os.path.join(
                    IMAGE_CACHE_DIR, f"{safe}_p{page_1based}_x{xref}.{ext}"
                )
                if not os.path.exists(out):
                    with open(out, "wb") as fh:
                        fh.write(base.get("image", b""))
                paths.append(out)

            if paths:
                return paths

            # Fallback: render the whole page as a PNG thumbnail.
            out = os.path.join(IMAGE_CACHE_DIR, f"{safe}_p{page_1based}_page.png")
            if not os.path.exists(out):
                pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6))
                pix.save(out)
            return [out]
        finally:
            doc.close()
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[app] extract_page_images failed for {source} p{page_1based}: {exc}")
        return []


def render_inline_images(image_refs):
    """Display the actual images/diagrams from cited pages beneath a response."""
    if not image_refs:
        return
    shown = 0
    st.markdown("**🖼️ Images / diagrams from the sources:**")
    for ref in image_refs:
        name = ref.get("name", "Unknown")
        page = ref.get("page")
        paths = extract_page_images(name, page)
        for p in paths:
            if shown >= 6:  # keep the response tidy
                return
            caption = name if not page else f"{name} — p.{page}"
            try:
                st.image(p, caption=caption, use_container_width=True)
                shown += 1
            except Exception:
                st.markdown(f"_(could not display image from {caption})_")


# A document/collection noun: document(s), doc(s), file(s), pdf(s), knowledge base.
_DOC_NOUN_RE = re.compile(r"\b(documents?|docs?|files?|pdfs?|knowledge\s*base)\b")
# Words that signal an intent to enumerate / see what exists.
_LIST_INTENT_RE = re.compile(
    r"\b(list|show|display|name|enumerate|available|loaded|stored|indexed|"
    r"ingested|uploaded|present|do you have|have you got|are there|got any|"
    r"how many|what do you have)\b"
)
# Words that signal a *content* question about the docs (not a listing request).
_CONTENT_HINT_RE = re.compile(
    r"\b(say|says|said|tell|explain|describe|summar\w*|about|regarding|content|"
    r"mention|state|states|cover|covers|according)\b"
)


def is_document_listing_query(text):
    """Detect when the user is asking what documents are available.

    Robust to abbreviations ("doc"/"docs"/"pdf") and phrasings such as
    "list all available docs", "how many files do you have", "show me the
    documents". Content questions ("what does the document say about X") are
    excluded so they still go through normal retrieval.
    """
    t = text.lower().strip()

    # High-confidence phrases that always mean "list the knowledge base".
    for phrase in ("knowledge base", "what can i ask about",
                   "what do you have", "what all do you have"):
        if phrase in t:
            return True

    has_noun = bool(_DOC_NOUN_RE.search(t))
    if not has_noun:
        return False

    # A content question about the docs is not a listing request.
    if _CONTENT_HINT_RE.search(t):
        return False

    # Doc noun + an enumeration intent, or a "what/which <docs>" form.
    if _LIST_INTENT_RE.search(t):
        return True
    if re.search(r"\b(what|which|all)\b", t):
        return True
    return False


def build_document_listing():
    """Return a markdown answer listing every document in the knowledge base."""
    stored = list_storage_files()
    if not stored:
        return (
            "There are currently **no documents** in the knowledge base. "
            "Upload files or fetch from GitHub / Cloud using the sidebar to get started."
        )
    lines = [f"I currently have **{len(stored)} document(s)** in the knowledge base:\n"]
    for i, name in enumerate(stored, 1):
        url = ensure_static_copy(name)
        lines.append(f"{i}. [{name}]({url})" if url else f"{i}. {name}")
    lines.append("\nAsk me anything about their content and I'll cite the source.")
    return "\n".join(lines)


def index_storage_folder(progress_area=None):
    """Index every supported document in the storage folder.

    Rebuilds the vector store from the documents/ folder so that files placed
    there (outside the UI) become searchable with correct source citations.
    Returns (num_files_indexed, num_chunks).
    """
    files = list_storage_files()
    if not files:
        return 0, 0

    # Rebuild from scratch so re-indexing never creates duplicates.
    st.session_state.vectorstore = None
    st.session_state.documents_loaded = []

    indexed_names = []
    total_chunks = 0
    bar = progress_area.progress(0.0) if progress_area else None

    for i, fname in enumerate(files):
        fpath = os.path.join(config.DOCUMENTS_DIR, fname)
        if progress_area:
            progress_area.caption(f"Indexing {i + 1}/{len(files)}: {fname}")
        docs = load_single_document(fpath)
        if docs:
            chunks = split_documents(docs)
            if chunks and _add_to_vectorstore(chunks):
                indexed_names.append(fname)
                total_chunks += len(chunks)
        if bar:
            bar.progress((i + 1) / len(files))

    st.session_state.documents_loaded = [f"📄 {n}" for n in indexed_names]
    return len(indexed_names), total_chunks


# --- Sidebar: Document Sources ---
with st.sidebar:
    st.header("📁 Document Sources")

    source_tab = st.radio(
        "Choose source:",
        ["📤 Upload Files", "🐙 GitHub Repository", "☁️ Cloud Links"],
        horizontal=True,
    )

    # --- Tab 1: File Upload ---
    if source_tab == "📤 Upload Files":
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "docx", "doc"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX, DOC",
        )

        if uploaded_files and st.button("🔄 Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                all_chunks = []

                for uploaded_file in uploaded_files:
                    temp_path = os.path.join(config.DOCUMENTS_DIR, uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    docs = load_single_document(temp_path)
                    if docs:
                        chunks = split_documents(docs)
                        all_chunks.extend(chunks)
                        st.session_state.documents_loaded.append(
                            f"📄 {uploaded_file.name}"
                        )

                if _add_to_vectorstore(all_chunks):
                    st.success(
                        f"✅ Processed {len(uploaded_files)} file(s) "
                        f"({len(all_chunks)} chunks)"
                    )
                else:
                    st.error("No content could be extracted from the uploaded files.")

    # --- Tab 2: GitHub Repository ---
    elif source_tab == "🐙 GitHub Repository":
        repo_url = st.text_input(
            "GitHub Repository URL",
            placeholder="https://github.com/owner/repo",
            help="Enter a public repo URL or owner/repo format",
        )

        github_token = st.text_input(
            "GitHub Token (optional, for private repos)",
            type="password",
            help="Personal access token for private repository access",
        )

        file_type = st.radio(
            "Files to fetch:",
            ["📝 Documents only (PDF, DOCX, TXT, MD)", "💻 All files (including code)"],
        )
        include_code = "All files" in file_type

        if repo_url and st.button("🐙 Fetch from GitHub", type="primary"):
                with st.spinner(f"Fetching files from {repo_url}..."):
                    try:
                        token = github_token if github_token else None
                        gh_docs, gh_files, binary_saved = fetch_repo_files(
                            repo_url,
                            include_code=include_code,
                            github_token=token,
                        )

                        all_chunks = []

                        # Process text-based docs fetched directly
                        if gh_docs:
                            chunks = split_documents(gh_docs)
                            all_chunks.extend(chunks)

                        # Process binary files (PDF/DOCX) saved to documents/
                        for bin_path in binary_saved:
                            docs = load_single_document(bin_path)
                            if docs:
                                chunks = split_documents(docs)
                                all_chunks.extend(chunks)

                        if _add_to_vectorstore(all_chunks):
                            for f_path in gh_files:
                                st.session_state.documents_loaded.append(f"🐙 {f_path}")
                            st.success(
                                f"✅ Fetched {len(gh_files)} file(s) from GitHub "
                                f"({len(all_chunks)} chunks)"
                            )
                        else:
                            st.warning(
                                "No supported files found in the repository. "
                                "Try enabling 'All files' option."
                            )

                    except Exception as e:
                        st.error(f"❌ Error fetching from GitHub: {str(e)}")

    # --- Tab 3: Cloud Links (OneDrive / SharePoint / Google Drive) ---
    elif source_tab == "☁️ Cloud Links":
        st.markdown(
            "Paste sharing links from **OneDrive**, **SharePoint**, or **Google Drive** "
            "(one per line). The app auto-detects the source."
        )
        cloud_urls = st.text_area(
            "Cloud Sharing Links",
            placeholder=(
                "https://1drv.ms/b/s/AbCdEf...\n"
                "https://myorg.sharepoint.com/:b:/s/team/ExYz...\n"
                "https://drive.google.com/file/d/FILE_ID/view?usp=sharing\n"
                "https://docs.google.com/document/d/DOC_ID/edit"
            ),
            help=(
                "Supported sources:\n\n"
                "**OneDrive / SharePoint:**\n"
                "  Right-click file → Share → Copy link (set 'Anyone with the link')\n\n"
                "**Google Drive:**\n"
                "  Right-click file → Share → 'Anyone with the link' → Copy link\n\n"
                "Supported file types: PDF, DOCX, PPTX, TXT, CSV, MD"
            ),
            height=120,
        )

        if cloud_urls.strip() and st.button("☁️ Fetch from Cloud", type="primary"):
            urls = [u.strip() for u in cloud_urls.strip().splitlines() if u.strip()]
            total_chunks = 0
            total_files = 0

            for url in urls:
                with st.spinner(f"Downloading: {url[:60]}..."):
                    try:
                        # Auto-detect source
                        if "drive.google.com" in url or "docs.google.com" in url:
                            cloud_docs, cloud_files, binary_saved = fetch_google_drive_file(url)
                            source_icon = "📗"
                        elif "sharepoint.com" in url or "1drv.ms" in url or "onedrive.live.com" in url:
                            cloud_docs, cloud_files, binary_saved = fetch_onedrive_file(url)
                            source_icon = "☁️"
                        else:
                            st.warning(f"⚠️ Unrecognized URL: {url[:60]}")
                            continue

                        all_chunks = []

                        if cloud_docs:
                            chunks = split_documents(cloud_docs)
                            all_chunks.extend(chunks)

                        for bin_path in binary_saved:
                            docs = load_single_document(bin_path)
                            if docs:
                                chunks = split_documents(docs)
                                all_chunks.extend(chunks)

                        if _add_to_vectorstore(all_chunks):
                            for f_name in cloud_files:
                                st.session_state.documents_loaded.append(f"{source_icon} {f_name}")
                            total_chunks += len(all_chunks)
                            total_files += len(cloud_files)
                        else:
                            st.warning(f"No content extracted from: {url[:60]}")

                    except Exception as e:
                        st.error(f"❌ {str(e)}")

            if total_files > 0:
                st.success(
                    f"✅ Fetched {total_files} file(s) from cloud storage "
                    f"({total_chunks} chunks indexed)"
                )
    # --- Stored Documents (documents/ folder) ---
    st.divider()
    st.subheader("🗂️ Document Storage")
    _stored = list_storage_files()
    st.caption(f"{len(_stored)} document(s) in the storage folder.")

    if _stored and st.session_state.vectorstore is None:
        st.info(
            "Stored documents are preserved. Use the button below only when "
            "you want to build or refresh the search index."
        )

    if _stored and st.button("🔄 Build / re-index search index"):
        _prog = st.container()
        with st.spinner("Re-indexing documents from storage folder..."):
            n_files, n_chunks = index_storage_folder(progress_area=_prog)
        st.session_state.storage_indexed = True
        st.success(f"✅ Indexed {n_files} stored document(s) ({n_chunks} chunks)")
        st.rerun()

    if st.session_state.documents_loaded:
        st.divider()
        st.subheader("Loaded Documents")
        for doc_name in st.session_state.documents_loaded:
            st.markdown(f"- {doc_name}")

    # --- Clear All ---
    st.divider()
    if st.button("🗑️ Clear All Documents"):
        st.session_state.vectorstore = None
        st.session_state.documents_loaded = []
        st.session_state.chat_history = []
        if os.path.exists(config.VECTORSTORE_DIR):
            shutil.rmtree(config.VECTORSTORE_DIR)
            os.makedirs(config.VECTORSTORE_DIR)
        st.success("All documents cleared.")
        st.rerun()


# --- Main Chat Interface ---
# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        sd = message.get("sources_detail")
        if sd:
            st.markdown(render_sources_markdown(sd))
        elif message.get("sources"):
            # Backward compatibility with earlier messages.
            st.caption(f"📚 Sources: {', '.join(message['sources'])}")
        render_inline_images(message.get("image_refs"))

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.chat_history.append({"role": "user", "content": question})

    sources_detail = []
    image_refs = []

    # Generate response
    if is_document_listing_query(question):
        # Answer "what documents do you have?" directly from the knowledge base.
        response_text = build_document_listing()
    elif st.session_state.vectorstore is None:
        response_text = (
            "⚠️ No documents loaded yet. Please upload documents "
            "using the sidebar to get started."
        )
    else:
        with st.spinner("Searching documents..."):
            try:
                chain_and_retriever = create_rag_chain(st.session_state.vectorstore)
                result = query_documents(chain_and_retriever, question)
                response_text = result["answer"]
                sources_detail = result.get("sources_detail", [])
                image_refs = result.get("image_refs", [])
            except Exception as e:
                response_text = (
                    f"❌ Error generating response: {str(e)}\n\n"
                    "Make sure Ollama is running with the configured model."
                )

    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(response_text)
        src_md = render_sources_markdown(sources_detail)
        if src_md:
            st.markdown(src_md)
        render_inline_images(image_refs)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": response_text,
            "sources_detail": sources_detail,
            "image_refs": image_refs,
        }
    )
