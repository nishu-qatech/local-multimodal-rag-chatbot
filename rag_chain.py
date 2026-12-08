"""RAG chain module for question answering."""

from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS

import config


RAG_PROMPT_TEMPLATE = """You are a helpful document search assistant. The context below contains passages retrieved from one or more uploaded documents. Each passage is labeled with its source filename.

Passages may be one of three kinds:
- Plain text from the document.
- A TABLE, written in markdown (lines with | pipes). Read the rows and columns and extract the exact values, amounts, dates and labels from them.
- Text extracted from an IMAGE or DIAGRAM. Such a passage BEGINS with "[IMAGE/DIAGRAM ...]" and IS the text of a picture/diagram in the document. The words and labels inside it ARE what the diagram shows.

CRITICAL RULES:
- If a passage begins with "[IMAGE/DIAGRAM ...]", that passage IS a diagram from the document. When the question asks what a diagram shows or its components/parts, the labels and terms listed in that passage ARE the answer - list them directly. NEVER say "I couldn't find a diagram" or "not explicitly shown in a diagram" when an [IMAGE/DIAGRAM ...] passage is present; use it.
- If a passage is a TABLE, extract the exact values from its cells to answer.
- Tables and image/diagram passages are authoritative document content, exactly like plain text.
- Answer directly. Do not describe the search process or discuss irrelevant passages.
- For questions asking "which", "list", or "all", include every matching item present in the retrieved passages; do not shorten or summarize the list.

Use ONLY the information in the context to answer the question. Read every passage and pick the ones that actually answer the question, even if they come from different documents. When you use information from a passage, cite its source filename. If the answer is genuinely not present in ANY passage (text, table, or image/diagram), reply exactly: "I couldn't find relevant information in the uploaded documents."

Context from documents:
{context}

Question: {question}

Answer (cite the source filename(s) you used):"""


def get_llm():
    """Get the Ollama LLM instance."""
    return Ollama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.1,
    )


def format_docs(docs):
    """Format retrieved documents into a single, source-labeled context string."""
    blocks = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        loc = f"{source}, page {page + 1}" if isinstance(page, int) else source
        blocks.append(f"[Passage {i} | Source: {loc}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def create_rag_chain(vectorstore: FAISS):
    """Create a RAG chain with the given vector store.

    Uses relevance-ranked retrieval so adjacent passages from the strongest
    matching document are not discarded.
    """
    llm = get_llm()

    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": config.TOP_K_RESULTS,
        },
    )

    # Retrieval is performed once in query_documents so that the cited sources
    # always match exactly what the LLM read.
    answer_chain = prompt | llm | StrOutputParser()

    return answer_chain, retriever


def query_documents(chain_and_retriever, question: str) -> dict:
    """Query the RAG chain and return answer with sources."""
    answer_chain, retriever = chain_and_retriever

    # Retrieve once — reuse the same passages for both the answer and citations.
    source_docs = retriever.invoke(question)
    context = format_docs(source_docs)

    answer = answer_chain.invoke({"context": context, "question": question})

    sources = []
    for doc in source_docs:
        source_name = doc.metadata.get("source", "Unknown")
        if source_name not in sources:
            sources.append(source_name)

    # Structured source detail (best/first page per source) for hyperlinks and
    # to surface which passages came from tables or images/diagrams.
    sources_detail = []
    seen = set()
    for doc in source_docs:
        name = doc.metadata.get("source", "Unknown")
        if name in seen:
            continue
        seen.add(name)
        page = doc.metadata.get("page")
        sources_detail.append(
            {
                "name": name,
                "page": (page + 1) if isinstance(page, int) else None,
                "content_type": doc.metadata.get("content_type", "text"),
            }
        )

    # Image/diagram references (source + page) for inline image rendering.
    # Kept separately from sources_detail so an image passage is surfaced even
    # when a higher-ranked text passage from the same document exists.
    image_refs = []
    seen_img = set()
    for doc in source_docs:
        if doc.metadata.get("content_type") != "image":
            continue
        name = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        key = (name, page if isinstance(page, int) else -1)
        if key in seen_img:
            continue
        seen_img.add(key)
        image_refs.append(
            {
                "name": name,
                "page": (page + 1) if isinstance(page, int) else None,
                "ocr_text": doc.page_content,
            }
        )

    return {
        "answer": answer,
        "sources": sources,
        "sources_detail": sources_detail,
        "image_refs": image_refs,
        "source_documents": source_docs,
    }
