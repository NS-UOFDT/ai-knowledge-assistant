# AI Knowledge Assistant

A local Retrieval-Augmented Generation (RAG) web application built with FastAPI, PostgreSQL, NumPy, and Ollama. Upload PDF, Markdown, or plain text documents and ask questions grounded in your uploaded files with page-level source citations.

## Features

- **Offline Execution:** Uses Ollama locally (`llama3.2` for answer generation and `nomic-embed-text` for 768-dimensional embeddings) with no external API keys required.
- **PDF & Text Ingestion:** Extracts text page-by-page with `pypdf`, splits content into overlapping 1,000-character chunks, and preserves `[Page N]` markers.
- **Background Indexing:** Embeds chunks in batches of 32 and bulk-inserts vectors into PostgreSQL while tracking live progress.
- **Extension-Free Vector Search:** Stores embeddings in a standard PostgreSQL `DOUBLE PRECISION[]` column and computes cosine similarity with NumPy.
- **Web Interface & REST API:** Includes a browser UI for uploading books and chatting, alongside interactive OpenAPI docs at `/docs`.

## Project Structure

```text
ai-knowledge-assistant/
├── app/
│   ├── __init__.py
│   ├── db.py          # PostgreSQL connection and cursor context manager
│   ├── main.py        # FastAPI routes, validation models, and background tasks
│   └── rag.py         # PDF parsing, chunking, Ollama client, and NumPy ranking
├── static/
│   └── index.html     # Browser frontend
├── .env.example       # Environment variable template
├── .gitignore
├── README.md
├── requirements.txt
└── schema.sql         # PostgreSQL table definitions
```

## Prerequisites

- Python 3.10+
- PostgreSQL 14+
- [Ollama](https://ollama.com) installed locally

Pull the required local models once:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Setup & Installation

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/ai-knowledge-assistant.git
   cd ai-knowledge-assistant
   python -m venv .venv
   ```

2. **Activate the virtual environment and install dependencies:**
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. **Create the PostgreSQL database and tables:**
   Create a database in pgAdmin 4 or `psql` (e.g., `ai_knowledge_assistant`) and execute `schema.sql` against it.

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and enter your PostgreSQL credentials:
   ```bash
   cp .env.example .env
   ```

5. **Run the application:**
   Make sure Ollama is running, then start FastAPI:
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/` for the web UI or `http://127.0.0.1:8000/docs` for the Swagger API documentation.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web interface |
| `GET` | `/health` | Health check |
| `GET` | `/db-test` | Verifies PostgreSQL connectivity |
| `POST` | `/documents/upload` | Uploads a `.pdf`, `.txt`, or `.md` file and indexes chunks in the background |
| `GET` | `/documents/status/{id}` | Returns live chunk indexing progress for an uploaded document |
| `POST` | `/documents` | Saves and indexes raw JSON text |
| `GET` | `/documents` | Lists all documents with chunk counts |
| `GET` | `/documents/search?q=` | Case-insensitive keyword search across titles and content |
| `GET` | `/documents/{id}` | Retrieves a single document by ID |
| `PUT` | `/documents/{id}` | Updates a document and reindexes its chunks |
| `DELETE` | `/documents/{id}` | Deletes a document and cascades to its chunks |
| `POST` | `/documents/reindex` | Rebuilds embeddings for all stored documents |
| `POST` | `/ask` | Retrieves top matching chunks and generates a cited answer |