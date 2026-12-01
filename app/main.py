from pathlib import Path
from typing import Optional
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from psycopg2.extras import execute_values
from pydantic import BaseModel, Field

from app.db import get_db_cursor
from app.rag import (
    chunk_pdf_pages,
    chunk_text,
    extract_pdf_pages,
    generate_answer,
    get_embedding,
    get_embeddings_batch,
    rank_chunks,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="AI Knowledge Assistant",
    description="Offline RAG backend using FastAPI, PostgreSQL, NumPy, and Llama",
    version="1.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Tracks live chunking & embedding progress for uploaded books
INDEXING_STATUS: dict[int, dict] = {}
EMBED_BATCH_SIZE = 32


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=12)


class DocumentRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)


def index_chunks_list(
    document_id: int,
    chunks: list[str],
    pages_count: Optional[int] = None,
) -> int:
    """Embed chunks in batches and bulk-insert into PostgreSQL."""
    total = len(chunks)
    INDEXING_STATUS[document_id] = {
        "document_id": document_id,
        "status": "processing",
        "processed_chunks": 0,
        "total_chunks": total,
        "pages": pages_count,
        "error": None,
    }

    try:
        with get_db_cursor(commit=True) as cursor:
            cursor.execute(
                "DELETE FROM document_chunks WHERE document_id = %s",
                (document_id,),
            )

            for start in range(0, total, EMBED_BATCH_SIZE):
                batch_texts = chunks[start : start + EMBED_BATCH_SIZE]
                batch_embeddings = get_embeddings_batch(batch_texts)

                rows_to_insert = [
                    (document_id, start + offset, text_val, emb_val)
                    for offset, (text_val, emb_val) in enumerate(
                        zip(batch_texts, batch_embeddings)
                    )
                ]

                execute_values(
                    cursor,
                    """
                    INSERT INTO document_chunks (document_id, chunk_index, chunk_text, embedding)
                    VALUES %s
                    """,
                    rows_to_insert,
                    page_size=100,
                )

                INDEXING_STATUS[document_id]["processed_chunks"] = min(
                    total, start + len(batch_texts)
                )

        INDEXING_STATUS[document_id]["status"] = "ready"
        return total

    except Exception as exc:
        detail = getattr(exc, "detail", str(exc))
        INDEXING_STATUS[document_id]["status"] = "error"
        INDEXING_STATUS[document_id]["error"] = detail
        raise


@app.get("/")
def home():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "message": "AI Knowledge Assistant is running! Create static/index.html for the web UI.",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/db-test")
def test_database():
    with get_db_cursor() as cursor:
        cursor.execute("SELECT 1")
    return {"message": "PostgreSQL connected successfully!"}


@app.get("/documents/status/{document_id}")
def get_indexing_status(document_id: int):
    if document_id in INDEXING_STATUS:
        return INDEXING_STATUS[document_id]

    with get_db_cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM document_chunks WHERE document_id = %s",
            (document_id,),
        )
        row = cursor.fetchone()
        count = row[0] if row is not None else 0

    return {
        "document_id": document_id,
        "status": "ready" if count > 0 else "unindexed",
        "processed_chunks": count,
        "total_chunks": count,
        "pages": None,
        "error": None,
    }


@app.post("/documents")
def add_document(document: DocumentRequest):
    with get_db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO documents (title, content)
            VALUES (%s, %s)
            RETURNING id
            """,
            (document.title, document.content),
        )
        inserted_row = cursor.fetchone()
        if inserted_row is None:
            raise HTTPException(
                status_code=500,
                detail="Document was inserted, but no ID was returned.",
            )
        document_id = inserted_row[0]

    chunks = chunk_text(document.content)
    chunks_indexed = index_chunks_list(document_id, chunks)

    return {
        "message": "Document saved and indexed successfully!",
        "id": document_id,
        "chunks_indexed": chunks_indexed,
    }


@app.post("/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    filename = file.filename or "untitled"
    lower_name = filename.lower()
    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pages_count: Optional[int] = None

    if lower_name.endswith(".pdf"):
        pages = extract_pdf_pages(raw_bytes)
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No selectable text found in PDF (scanned image PDFs need OCR first).",
            )
        pages_count = len(pages)
        full_content = "\n\n".join(
            f"[Page {page_num}]\n{page_text}" for page_num, page_text in pages
        )
        chunks = chunk_pdf_pages(pages)
    elif lower_name.endswith((".txt", ".md")):
        full_content = raw_bytes.decode("utf-8", errors="ignore").strip()
        if not full_content:
            raise HTTPException(status_code=400, detail="Text file is empty.")
        chunks = chunk_text(full_content)
    else:
        raise HTTPException(
            status_code=400,
            detail="Only .pdf, .txt, and .md files are supported.",
        )

    with get_db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO documents (title, content)
            VALUES (%s, %s)
            RETURNING id
            """,
            (filename, full_content),
        )
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(
                status_code=500,
                detail="Failed to retrieve the uploaded document ID.",
            )
        document_id = row[0]

    INDEXING_STATUS[document_id] = {
        "document_id": document_id,
        "status": "processing",
        "processed_chunks": 0,
        "total_chunks": len(chunks),
        "pages": pages_count,
        "error": None,
    }

    background_tasks.add_task(index_chunks_list, document_id, chunks, pages_count)

    return {
        "message": "Book uploaded! Indexing chunks in background.",
        "id": document_id,
        "title": filename,
        "pages": pages_count,
        "total_chunks": len(chunks),
    }


@app.post("/documents/reindex")
def reindex_all_documents():
    with get_db_cursor() as cursor:
        cursor.execute("SELECT id, content FROM documents ORDER BY id ASC")
        rows = cursor.fetchall()

    total_chunks = 0
    for doc_id, content in rows:
        chunks = chunk_text(content)
        total_chunks += index_chunks_list(doc_id, chunks)

    return {
        "message": "All documents reindexed successfully!",
        "documents_processed": len(rows),
        "total_chunks": total_chunks,
    }


@app.get("/documents")
def get_documents():
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT
                d.id,
                d.title,
                LEFT(d.content, 240) AS preview,
                d.created_at,
                COUNT(dc.id) AS chunk_count
            FROM documents d
            LEFT JOIN document_chunks dc ON dc.document_id = d.id
            GROUP BY d.id, d.title, d.content, d.created_at
            ORDER BY d.id DESC
            """
        )
        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "title": row[1],
            "preview": row[2],
            "created_at": row[3],
            "chunk_count": row[4],
        }
        for row in rows
    ]


@app.get("/documents/search")
def search_documents(q: str = Query(min_length=1, max_length=100)):
    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT id, title, content, created_at
            FROM documents
            WHERE title ILIKE %s OR content ILIKE %s
            """,
            (f"%{q}%", f"%{q}%"),
        )
        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "title": row[1],
            "content": row[2],
            "created_at": row[3],
        }
        for row in rows
    ]


@app.get("/documents/{document_id}")
def get_document(document_id: int):
    with get_db_cursor() as cursor:
        cursor.execute(
            "SELECT id, title, content, created_at FROM documents WHERE id = %s",
            (document_id,),
        )
        row = cursor.fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "id": row[0],
        "title": row[1],
        "content": row[2],
        "created_at": row[3],
    }


@app.put("/documents/{document_id}")
def update_document(document_id: int, document: DocumentRequest):
    with get_db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            UPDATE documents
            SET title = %s, content = %s
            WHERE id = %s
            """,
            (document.title, document.content, document_id),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Document not found")

    chunks = chunk_text(document.content)
    chunks_indexed = index_chunks_list(document_id, chunks)

    return {
        "message": "Document updated and reindexed successfully!",
        "chunks_indexed": chunks_indexed,
    }


@app.delete("/documents/{document_id}")
def delete_document(document_id: int):
    with get_db_cursor(commit=True) as cursor:
        cursor.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Document not found")

    INDEXING_STATUS.pop(document_id, None)
    return {"message": "Document deleted successfully!"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    query_embedding = get_embedding(request.question)

    with get_db_cursor() as cursor:
        cursor.execute(
            """
            SELECT
                dc.document_id,
                d.title,
                dc.chunk_text,
                dc.embedding
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            """
        )
        rows = cursor.fetchall()

    if not rows:
        return {
            "question": request.question,
            "answer": "Your knowledge base is empty or still indexing chunks. Upload a book first and wait for indexing to finish.",
            "sources": [],
        }

    relevant_chunks = rank_chunks(
        query_embedding=query_embedding,
        rows=rows,
        top_k=request.top_k,
        min_similarity=0.28,
    )

    if not relevant_chunks:
        return {
            "question": request.question,
            "answer": "I could not find relevant passages in your uploaded documents to answer that question.",
            "sources": [],
        }

    answer = generate_answer(request.question, relevant_chunks)

    return {
        "question": request.question,
        "answer": answer,
        "sources": relevant_chunks,
    }