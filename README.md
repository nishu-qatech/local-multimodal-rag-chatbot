# Local RAG Document Search Chatbot

A research prototype for question-answering over document collections using local retrieval-augmented generation (RAG). The application extracts document content, retrieves supporting passages and generates an answer using Ollama, with source information for manual verification.

**Author:** Nishu Kumari  
**Programme:** MSc Machine Learning and Artificial Intelligence, Liverpool John Moores University  
**Student ID:** 1229716  
**Supervisor:** Shubham Gupta

**Documentation revision:** December 2026. New demonstration screenshots were captured on **8 December 2026**; they are separate from the historical thesis evaluation.

**Thesis:** *A Privacy-Preserving Multimodal Retrieval-Augmented Generation Framework Using Local Language Models for Trustworthy Question-Answering over Private Document Collections*

> This is a research demonstrator, not a production-ready system or a substitute for professional advice. Local inference does not guarantee correct answers, formal privacy protection or regulatory compliance.

## Features and scope

- Direct loading of PDF, DOCX, DOC and TXT files; repository and supported cloud-link ingestion are separate entry points.
- Native PDF text extraction, Markdown-serialised tables and optical character recognition (OCR) of selected embedded images.
- Local `nomic-embed-text` embeddings and a persistent FAISS vector index.
- One dense similarity retrieval per question, using the top five passages.
- Local answer generation with `llama3.2:3b` at temperature `0.1`.
- Streamlit interface with question input, source links, page information and image inspection.
- A context-only prompt that instructs the model to refuse when evidence is absent.

"Multimodal" describes ingestion of text, tables and OCR text into a text-based retrieval pipeline. It does **not** imply demonstrated joint visual-language or spatial reasoning. The prompt encourages evidence-bounded answers but does not enforce or verify every claim.

## Architecture

![Local RAG system architecture](docs/architecture/system_architecture.png)

```text
Documents -> text / table / OCR extraction -> overlapping chunks
          -> local embeddings -> FAISS index

Question -> local embedding -> top-five similarity retrieval
         -> labelled evidence context -> local language model
         -> answer + source metadata in Streamlit
```

The same retrieved passages supply both model context and displayed source metadata. Source details are de-duplicated by filename and retain the first page/type; they are not an exhaustive claim-to-passage attribution map.

The final retrieval path does not implement query decomposition, named-source filtering, per-source quotas, lexical fusion, reranking or a calibrated relevance threshold.

## User interface

![RAG chatbot document-ingestion interface](docs/screenshots/rag_chatbot_ui.png)

This user-supplied prototype screenshot is cropped and its cloud-sharing link is hidden. Its example status of one fetched file and 127 indexed chunks is not the final research-index measurement. No generated answer is displayed in this screenshot.

Additional `rag-ready-20261208-*.png` and `rag-activity-20261208-*.png` files are **December 2026 demonstrations**, not the original evaluation evidence. See [the screenshot register](docs/screenshots/README.md) for capture dates and interpretation limits. Their timestamps do not change the retained evaluation date of 16 September 2026.

## Requirements

- Python with support for the packages in `requirements.txt`. The current local development environment uses Python 3.13; this is not a verified historical experiment environment or a guarantee of compatibility with every Python version.
- [Ollama](https://ollama.com/) installed and its local service running.
- Sufficient disk space for the models and documents. The thesis investigated a 16 GB CPU-only Windows computer; response times can be substantial.
- Internet access for initial package/model downloads, possible initial OCR-model downloads and any repository/cloud ingestion.

`requirements.txt` uses minimum versions rather than a fully pinned environment. A fresh installation has not been validated as part of this README revision. Legacy DOC/Word parsing can require additional dependencies from the underlying document parser.

## Setup on Windows

Download or clone this repository, then open PowerShell in its root directory.

### 1. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

Using the environment's Python directly avoids requiring activation-script permissions.

### 2. Download the local models

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

Ensure Ollama is running. The default endpoint is `http://localhost:11434`; if its service is not already running, start Ollama through its installed application or run `ollama serve` in another terminal. Do not start a second server when one is already listening.

### 3. Start the interface

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app.py
```

Run this command from the repository root so Streamlit reads `.streamlit\config.toml`. Open the local URL printed by Streamlit, typically `http://localhost:8501`. Keep the terminal running; press `Ctrl+C` to stop the application.

## First use and sample workflow

1. Select **Upload Files** in the sidebar.
2. Choose a permitted PDF, DOCX, DOC or TXT file and select **Process Documents**.
3. Wait for extraction, embedding and indexing to finish.
4. Ask a question supported by that document.
5. Check the answer against the linked original source and page.

This package includes `sample_documents\demo_library.txt`, a synthetic demonstration document containing:

```text
The demonstration library opens at 9:00 AM on weekdays.
The demonstration library is closed on Sundays.
```

Upload it and ask: **"When does the demonstration library open on weekdays?"** Check whether the response is supported by the text. This is a suggested manual smoke test, not a recorded thesis result. See `sample_documents\README.md` for the expected supporting text and its limits.

The sidebar also provides repository and cloud-link options. Connector availability, permissions and document types can affect their behaviour; universal connector reliability was not evaluated. A file being stored locally does not necessarily mean it is indexed.

**Build / re-index search index** rebuilds from supported files in local storage. Use it deliberately: a rebuild replaces the persisted index and can omit repository-only content not present in the storage folder. Avoid repeatedly ingesting the same files, which can add duplicate passages.

## Command-line ingestion

For an existing local working collection, place approved source files directly in `documents` and run:

```powershell
& '.\.venv\Scripts\python.exe' ingest.py
```

The directory is created if absent. This command builds/replaces the index from supported files immediately inside `documents`; it is not a recursive dataset-folder importer.

To add a single file to an existing index, or create an index if none exists:

```powershell
& '.\.venv\Scripts\python.exe' ingest.py '.\documents\approved_sample.pdf'
```

Replace the example filename with an actual permitted file. For clickable original-source links, keep the corresponding source file in `documents`; indexing a file from another location alone does not copy it there.

## Configuration

The application defaults are defined in `config.py`; generation temperature is set in `rag_chain.py`.

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Answer-generation model |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlapping characters |
| `TOP_K_RESULTS` | `5` | Retrieved passages |
| `OCR_ENABLED` | `1` | Environment toggle for embedded-image OCR |
| `OCR_MIN_IMAGE_SIZE` | `120` | Minimum pixels in either image dimension |
| Generation temperature | `0.1` | Fixed in `rag_chain.py` |

Image OCR uses English recognition on CPU and retains recognised text longer than 15 characters. It is not a complete full-page scanning or handwriting solution.

Optional PowerShell environment overrides, set **before** starting the application:

```powershell
$env:OLLAMA_BASE_URL = 'http://localhost:11434'
$env:OLLAMA_MODEL = 'llama3.2:3b'
$env:OLLAMA_EMBEDDING_MODEL = 'nomic-embed-text'
$env:OCR_ENABLED = '0'
```

The example disables OCR for future ingestion; it does not remove existing OCR passages. Omit that override to use the default. Changing the embedding model requires rebuilding a compatible index. MMR-related settings exist in `config.py`, but the final question-answering path uses similarity retrieval, not MMR.

## Dataset and permissions

The thesis research-index snapshot contained **2,554 passages from 31 source identifiers**:

| Passage type | Count | Percentage |
|---|---:|---:|
| Plain text | 2,023 | 79.2% |
| Tables | 502 | 19.7% |
| OCR/image | 29 | 1.1% |

The convenience collection included insurance, legal/corporate, employment, technical and general-publication content. Source identifiers are not necessarily unique publications, and these counts do not measure extraction recall.

This package distributes only the synthetic demonstration dataset, **not the original research corpus**. Only share documents you are authorised to redistribute. Public download availability and private-repository access do not automatically grant redistribution rights.

If providing `sample_documents` or `dataset`:

- Review every file for confidentiality, personal information and permission/licence restrictions.
- Document its provenance, sharing permissions and intended use.
- Label a subset **"Demonstration dataset - not the complete thesis evaluation corpus."**
- Upload approved samples through the UI or copy them into local `documents` before ingestion; these proposed distribution folders are not automatically loaded.

The package `.gitignore` excludes local `documents`, `vectorstore` and `static` folders. Rebuilding with a different collection, software version or model can produce a different index and different answers. The sample dataset cannot reproduce the original seven-task evaluation.

## Recorded evaluation and findings

The retained representative evaluation ran on **16 September 2026**. It contains seven researcher-selected tasks, one execution each, with manual response assessment. Later thesis or presentation revisions are not new experiments.

| Case | Task | Outcome | Complete-response time |
|---|---|---|---:|
| T1 | Human Rights Policy headings | Accepted | 161.99 s |
| T2 | SurgiCare benefits / initial sum assured | Accepted | 113.84 s |
| T3 | Easy Health benefit amounts | Rejected: unsupported amounts | 84.98 s |
| T4 | LlamaIndex diagram labels | Accepted | 42.45 s |
| T5 | Sanchay Plus / Smart Pension comparison | Rejected: comparison not supplied | 76.12 s |
| T6 | Capital-of-France control | Accepted: document-bounded refusal | 40.08 s |
| T7 | Library newspaper list | Accepted | 64.37 s |

- **Response acceptance:** 5/7 = **71.4%**, including the refusal control.
- **Document-answering tasks:** 4/6 = **66.7%**.
- **Requested-source presence:** 5/6 = **83.3%**; this is **not Recall@5 or evidence sufficiency**.
- **Latency:** median **76.12 s**, mean **83.40 s**, range **40.08-161.99 s**. The median exceeded the 30-second target.

T3 combined Easy Health information with unsupported amounts matching another policy. The Easy Health schedule leaves sum insured unfilled. T5's saved metadata includes Smart Pension but not the other required comparison source. Mixed-source interference and specific timing bottlenecks are hypotheses, not definitively established causes.

The original project's retained record is `thesis_evidence\representative_evaluation_2026-09-16.json`. That archive, original document collection and academic submission files are not included in this minimal distribution. The figures above summarise the documented thesis results; they are not results obtained from the supplied demo dataset. See `docs\README.md` for the package scope.

## Evaluation limits and future work

The seven-item pilot is not a held-out benchmark or a population reliability estimate. There was no independent second annotator, completed RAGAs study, controlled ablation, measured claim-level attribution accuracy, stage-level timing or peak-RAM profile. The proposed **240-question benchmark remains incomplete**.

Table/list and diagram-label successes do not prove an improvement over text-only retrieval. Displaying citations does not verify each answer claim. The system can produce unsupported answers despite a context-only prompt.

Candidate improvements include source-aware retrieval, per-entity comparison coverage, hybrid retrieval, reranking, numeric evidence checks, calibrated refusal, claim-level citations and measured latency optimisation. These are recommendations, not validated fixes.

## Project files

| File or directory | Purpose |
|---|---|
| `app.py` | Streamlit UI and source/image rendering |
| `config.py` | Runtime configuration |
| `document_loader.py` | Supported file loaders and chunking |
| `enhanced_pdf_loader.py` | PDF text, table and OCR extraction |
| `batch_embeddings.py` | Ollama embedding helper |
| `vectorstore_manager.py` | FAISS persistence and updates |
| `rag_chain.py` | Prompt, retrieval and answer generation |
| `ingest.py` | CLI ingestion |
| `github_loader.py` | Repository ingestion |
| `googledrive_loader.py`, `onedrive_loader.py` | Cloud-link ingestion |
| `.streamlit\config.toml` | Static source-serving configuration |
| `documents` | Local input storage; excluded from Git |
| `vectorstore` | Generated index; excluded from Git |
| `static` | Generated source copies / image cache; do not publish unreviewed |
| `sample_documents` | Included synthetic demonstration input and usage instructions |
| `docs` | Included architecture, sanitised UI screenshot and package-scope notes |

The original project's `run_tests.py` and `run_tests_new.py` are not included here. They are corpus-specific development integration/evaluation scripts, not isolated unit tests, and one contains a hard-coded local output path. This package provides the documented manual sample workflow rather than claiming to reproduce the archived experiment automatically.

## Privacy, safe use and submission

- Core embedding and generation run locally by default. Remote Ollama endpoints and repository/cloud fetching change data-transfer boundaries.
- `.streamlit\config.toml` enables static serving of copied original documents. Do not expose the app publicly or treat a source link as an access-control mechanism.
- Only load trusted local indexes: FAISS loading explicitly enables potentially unsafe deserialisation.
- Authentication, encrypted storage, multi-user isolation and production governance are outside the implemented scope.
- Never commit credentials, `.env`, private sharing links, virtual environments, caches, logs or unreviewed document copies. This package adds ignore rules for generated static content, logs and common secret-file names, but ignore rules are not a complete confidentiality check and do not protect files uploaded manually through GitHub's browser.
- Private GitHub access does not remove confidentiality or copyright obligations. For academic review, invite the professor and confirm that the invitation is accepted; a private repository URL alone is insufficient.

For reproducibility, record the assessed commit, your tested Python/package versions, Ollama model identifiers, permitted input collection and setup limitations. Do not imply that a revision-time environment snapshot is the exact historical experiment environment.
