import io
import os
from pathlib import Path
import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import HTTPException
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def extract_pdf_pages(raw_bytes: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, cleaned_text) pairs from a PDF file."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            reader.decrypt("")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read PDF file: {exc}",
        )

    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = " ".join(raw_text.split())
        if cleaned:
            pages.append((page_num, cleaned))

    return pages


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
    prefix: str = "",
) -> list[str]:
    """Split text into overlapping chunks without cutting words in half."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    effective_size = max(200, chunk_size - len(prefix))
    if len(cleaned) <= effective_size:
        return [f"{prefix}{cleaned}"]

    chunks: list[str] = []
    start = 0
    step = max(1, effective_size - overlap)
    text_len = len(cleaned)

    while start < text_len:
        end = min(text_len, start + effective_size)
        if end < text_len:
            # Snap backward to nearest sentence end or space
            split_at = max(
                cleaned.rfind(". ", start + effective_size // 2, end),
                cleaned.rfind(" ", start + effective_size // 2, end),
            )
            if split_at > start:
                end = split_at + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(f"{prefix}{piece}")

        if end >= text_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


def chunk_pdf_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Chunk an entire book page-by-page while preserving [Page N] markers."""
    all_chunks: list[str] = []
    for page_num, page_text in pages:
        page_chunks = chunk_text(
            page_text,
            chunk_size=chunk_size,
            overlap=overlap,
            prefix=f"[Page {page_num}] ",
        )
        all_chunks.extend(page_chunks)
    return all_chunks


def get_embedding(text: str) -> list[float]:
    return get_embeddings_batch([text])[0]


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of chunks in a single Ollama API call."""
    if not texts:
        return []

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBED_MODEL, "input": texts},
            timeout=180.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"]
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Make sure Ollama is running locally.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Embedding generation failed: {exc}",
        )


def rank_chunks(
    query_embedding: list[float],
    rows: list[tuple],
    top_k: int = 5,
    min_similarity: float = 0.28,
) -> list[dict]:
    """Rank chunks using NumPy cosine similarity."""
    query_vec = np.asarray(query_embedding, dtype=np.float64)
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0.0:
        return []

    valid_rows = [
        row for row in rows if row[3] and len(row[3]) == len(query_embedding)
    ]
    if not valid_rows:
        return []

    doc_matrix = np.asarray([row[3] for row in valid_rows], dtype=np.float64)
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    denominators = doc_norms * query_norm

    similarities = np.divide(
        doc_matrix @ query_vec,
        denominators,
        out=np.zeros(len(valid_rows), dtype=np.float64),
        where=denominators != 0.0,
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        if score >= min_similarity:
            doc_id, title, chunk_text_val, _ = valid_rows[int(idx)]
            results.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "chunk_text": chunk_text_val,
                    "similarity": round(score, 4),
                }
            )

    return results


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[Document: {item['title']} (ID {item['document_id']})]\n{item['chunk_text']}"
        for item in context_chunks
    )

    system_prompt = (
        "You are a helpful AI Knowledge Assistant. Answer the user's question "
        "using ONLY the provided document excerpts. If the answer is not in the "
        "excerpts, say clearly that you don't have enough information in the "
        "knowledge base. Cite the document titles and page numbers when available."
    )

    user_prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_LLM_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": 0.2},
            },
            timeout=180.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Make sure Ollama is running locally.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"LLM generation failed: {exc}",
        )