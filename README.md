# AGENTS.md — SmartIntelligence Project Guide

## Project Overview

**SmartIntelligence** is a Django 6.0 web application for intelligent document management. Users organize documents into **Projects**, upload files (PDFs, images), and leverage local LLM-powered AI (via Ollama) to index, analyze, classify, and query documents using RAG (Retrieval-Augmented Generation).

### Core Capabilities
- **Document Upload & Storage** — PDF, JPEG, PNG files stored per project
- **OCR & Text Extraction** — Tesseract OCR + PyMuPDF for PDF text layers
- **AI-Powered Analysis** — Document classification (Invoice/Receipt/Document/Photo), date extraction, location extraction
- **Vector Indexing** — ChromaDB with `mxbai-embed-large` embeddings for semantic search
- **RAG Query Pipeline** — LangGraph-based workflow with retrieval, grading, web search fallback (Tavily), hallucination checking
- **Django Admin** — Project and Document management

---

## Tech Stack

| Layer                | Technology                                                 |
|----------------------|------------------------------------------------------------|
| **Framework**        | Django 6.0, Django REST Framework 3.16                     |
| **LLM Runtime**      | Ollama (local) — `llama3.2`, `gemma3:4b`                   |
| **AI Orchestration** | LangChain 1.2, LangGraph 1.0.5                             |
| **Embeddings**       | Ollama `mxbai-embed-large` via `langchain-ollama`          |
| **Vector Store**     | ChromaDB (`langchain-chroma`)                              |
| **OCR**              | Tesseract (`pytesseract`), OpenCV, `pdf2image` (Poppler)   |
| **PDF Parsing**      | PyMuPDF (`fitz`), `pypdf`                                  |
| **Image Analysis**   | Ollama vision model (`gemma3:4b`)                          |
| **Web Search**       | Tavily Search API                                          |
| **Tokenizer**        | HuggingFace Transformers (`huggyllama/llama-7b` tokenizer) |
| **Frontend**         | Django templates, Bootstrap 4, jQuery, crispy-forms        |
| **Database**         | SQLite (dev), in-memory SQLite (test)                      |
| **Python**           | 3.13                                                       |

---

## Architecture & File Map

```
SmartIntelligence/
├── manage.py                  # Django entry point
├── Makefile                   # Dev commands (run, migrate, etc.)
├── requirements.txt           # Python dependencies
├── db.sqlite3                 # SQLite database
├── chroma.sqlite3             # ChromaDB vector store
├── out.log                    # Application log file
│
├── setup/                     # Django project config
│   ├── settings.py            # Settings (DEBUG=True, SQLite, apps, REST config)
│   ├── urls.py                # Root URL routing → intelligence app
│   ├── wsgi.py / asgi.py      # WSGI/ASGI entry points
│
├── intelligence/              # Main Django app
│   ├── models.py              # Data models: Project, Document, DocumentTag, DocumentDate, DocumentLocation, DocumentAnnotation
│   ├── views.py               # Template-based views: dashboard, project CRUD, document upload/detail
│   ├── api.py                 # REST API: HealthCheck, DocumentIndex, DocumentAnalyze, DocumentView (delete), ProjectQuery
│   ├── urls.py                # URL routing for views + API endpoints
│   ├── forms.py               # Crispy forms: CreateProject, UpdateProject, UploadDocument, ProjectQuery
│   ├── serializers.py         # DRF serializers: DocumentSerializer, QueryDocumentsSerializer
│   ├── admin.py               # Django admin config for Project + Document
│   ├── admin_forms.py         # (Empty — unused)
│   │
│   ├── workflow.py            # LangGraph RAG workflow: retrieve → grade → generate/websearch → hallucination check
│   ├── agents.py              # AgentHelper: LLM agent chains (RAG grader, hallucination grader, answer grader, query analyzer, summary)
│   ├── analyzing.py           # LangGraph sub-workflows for date extraction and location extraction from document text
│   ├── rag.py                 # Vector store operations: upload, delete, retrieve; OCR text extraction; image classification
│   ├── utils.py               # Utility belt (684 lines): OCR pipeline, image preprocessing, LLM completion, tokenization, image analysis/categorization
│   │
│   ├── templates/
│   │   ├── includes/          # base.html, header, footer, breadcrumb
│   │   └── intelligence/      # dashboard, project_detail, project_update, document_upload, document_detail
│   ├── static/                # CSS (Bootstrap), JS (jQuery, application.js, chat.js), images, fonts
│   └── migrations/            # Django migrations (0001–0005)
│
├── media/documents/           # Uploaded document files
└── models/                    # Cached HuggingFace tokenizer files
```

---

## Data Models

### Project
- `name` (CharField), `description` (TextField)
- Has many `Document` objects

### Document
- `project` (FK → Project), `title`, `document` (FileField → `documents/`)
- `file_type` (PDF/DOCX/TXT/HTML/PNG/JPG/UNKNOWN), `file_size`, `document_type` (Receipt/Invoice/Document/Photo/UNKNOWN)
- `created_at`, `updated_at`, `indexed` (bool)
- M2M `tags` → `DocumentTag`
- Related: `DocumentDate`, `DocumentLocation`, `DocumentAnnotation`

### DocumentDate
- `document` (FK), `date` (DateField), `description`

### DocumentLocation
- `document` (FK), `location`, `location_type` (City/Country/Continent/Region), `description`

### DocumentAnnotation
- `document` (FK), `annotation_type` (Comment/Highlight/Note/Main Idea/Customer Feedback/Address), `content`

### DocumentTag
- `name` (CharField)

---

## Key Workflows

### 1. Document Indexing (`POST /intelligence/document/index`)
1. Determine MIME type of uploaded file
2. **Images**: classify via vision model → if document/invoice/receipt: OCR → upload text chunks to ChromaDB; if photo: describe via vision model → upload description
3. **PDFs**: extract text layer (PyMuPDF) → fallback to OCR → upload to ChromaDB
4. Mark `document.indexed = True`

### 2. Document Analysis (`POST /intelligence/document/analyze`)
1. Determine MIME type and set `file_type`
2. Classify document category (vision model for images, text categorization for PDFs)
3. For PDFs: extract OCR text → extract date (LangGraph sub-workflow) → extract location (LangGraph sub-workflow)
4. Persist extracted date and location to `DocumentDate` and `DocumentLocation` models (clears previous extractions first to support re-analysis)
5. Set `document_type`, `file_size`, save

### 3. RAG Query (`POST /intelligence/project/query`)
1. Create vector store retriever for the project
2. Build LangGraph workflow: `route_chain` → `rag` or `summary`
3. RAG path: `retrieve` → `grade_documents` (relevance scoring) → `generate` (answer) or `websearch` (Tavily fallback)
4. Hallucination check → answer grading → retry loop (up to 5 retries)
5. Return generated answer

### 4. Date Extraction (`analyzing.py → extract_document_date`)
- LangGraph single-node workflow using `llama3.2` with structured output
- Extracts dates, validates certainty (≥0.5), filters future dates (>30 days) and dates before 2022, skips Jan 1 dates
- Returns the highest-certainty date

### 5. Location Extraction (`analyzing.py → extract_document_location`)
- LangGraph single-node workflow using `llama3.2` with structured output
- Extracts location name, type (City/Country/Continent/Region), description
- Filters by certainty ≥ 0.5

---

## API Endpoints

| Method | Path                             | View                    | Description                                   |
|--------|----------------------------------|-------------------------|-----------------------------------------------|
| GET    | `/intelligence/health/`          | `HealthCheckView`       | Health check                                  |
| POST   | `/intelligence/document/index`   | `DocumentIndexView`     | Index a document into ChromaDB                |
| POST   | `/intelligence/document/analyze` | `DocumentAnalyzingView` | Analyze document (classify, extract metadata) |
| DELETE | `/intelligence/document/<id>`    | `DocumentView`          | Delete a document                             |
| POST   | `/intelligence/project/query`    | `ProjectQueryView`      | Query project documents via RAG               |

### Web Views
| Method   | Path                                           | View              | Description                |
|----------|------------------------------------------------|-------------------|----------------------------|
| GET/POST | `/intelligence/dashboard`                      | `dashboard`       | List projects, create new  |
| GET      | `/intelligence/project/detail/<id>/<slug>/`    | `project_detail`  | Project detail + documents |
| GET/POST | `/intelligence/project/update/<id>/<slug>/`    | `project_update`  | Edit project               |
| GET/POST | `/intelligence/project/<id>/document_upload/`  | `document_upload` | Upload document            |
| GET      | `/intelligence/project/<id>/document/<doc_id>` | `document_detail` | Document detail + metadata |

---

## Configuration & Secrets

### Hardcoded Values (Need Attention)
- **Django SECRET_KEY** in `settings.py` — insecure default, must be externalized
- **Tavily API key** in `workflow.py` line 63 — hardcoded: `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`
- **Superuser credentials** in `Makefile` comment — `mrommel` / `c5Aws5L5LKIeRJs3`
- **Ollama base URL** hardcoded in multiple places: `http://localhost:11434` / `http://127.0.0.1:11434`

### LLM Models Used
- `llama3.2` / `llama3.2:latest` — text generation, date/location extraction, grading
- `gemma3:4b` — image analysis, document classification
- `mxbai-embed-large` — vector embeddings

---

## Known Issues & TODOs

### Critical
1. ~~**Date/location extraction results not persisted**~~ — **RESOLVED**: `DocumentDate` and `DocumentLocation` model objects are now created in `api.py` after extraction; previous extractions are cleared on re-analysis
2. **Tavily API key hardcoded** — should use environment variable or Django settings
3. **Django SECRET_KEY insecure** — must be moved to environment variable for production
4. **Credentials in Makefile** — superuser password visible in plain text

### Code Quality
5. **`utils.py` is 684 lines** — monolithic file mixing OCR, image analysis, LLM completion, tokenization; should be split into focused modules
6. **Duplicate `ollama==0.6.1`** in `requirements.txt` (lines 15 and 20)
7. **Duplicate `pillow==11.3.0`** in `requirements.txt` (lines 8 and 41)
8. **`admin_forms.py` is empty** — remove or implement
9. **`management/commands/`** — only contains empty `__init__.py`, no custom commands
10. **Inconsistent print vs logging** — many files use `print()` for debugging instead of the `logging` module; `workflow.py` and parts of `utils.py` use proper logging, but `api.py`, `rag.py`, `analyzing.py` use print statements
11. **Commented-out code** — extensive commented-out debug prints throughout `analyzing.py`, `api.py`, `workflow.py`, `rag.py`
12. **No type annotations on some view functions** — `views.py` functions lack return type annotations

### Testing
13. **No tests** — `tests.py` is empty; no test coverage for models, views, API, workflows, or utility functions
14. **No CI/CD configuration** — no GitHub Actions, no linting config, no pre-commit hooks

### Architecture
15. **No async support** — LLM calls are synchronous and blocking; long-running indexing/analysis operations block the request thread
16. **No task queue** — document indexing and analysis should use Celery or Django-Q for background processing
17. **No pagination** on dashboard project listing or document lists
18. **No authentication/authorization** on API endpoints — anyone can index, analyze, delete documents
19. **No rate limiting** on LLM-heavy endpoints
20. **ChromaDB persists to project root** (`persist_directory="."`) — should use a dedicated directory
21. **`FileSystemStorage` temp file handling** in `api.py` — files are saved to default storage then deleted; should use `tempfile` instead
22. **No input validation** for document text length before sending to LLM — very long documents could cause issues
23. **Hardcoded date validation rules** in `analyzing.py` — `datetime.date(2022, 1, 1)` lower bound and 30-day future limit are arbitrary

### Frontend
24. **No loading indicators** for async API operations (index, analyze, query)
25. **No error handling UI** for failed API calls
26. **Hardcoded URLs** in templates and views (e.g., `/intelligence/dashboard`) instead of using `{% url %}` template tag and `reverse()`

---

## Improvement Roadmap

### Phase 1: Stability & Security
- [ ] Move all secrets to environment variables (SECRET_KEY, TAVILY_API_KEY, Ollama URLs)
- [ ] Remove credentials from Makefile
- [ ] Add authentication to API endpoints (DRF token auth or session auth)
- [x] Persist extracted dates and locations to database (resolve TODOs in `api.py`)
- [ ] Fix duplicate dependencies in `requirements.txt`
- [ ] Add basic test suite (models, API endpoints, form validation)

### Phase 2: Code Quality
- [ ] Split `utils.py` into modules: `ocr.py`, `image_analysis.py`, `llm.py`, `tokenization.py`
- [ ] Replace `print()` statements with proper `logging` throughout
- [ ] Remove commented-out code and dead code (`admin_forms.py`)
- [ ] Add type annotations consistently across all modules
- [ ] Use Django's `reverse()` and `{% url %}` instead of hardcoded URLs
- [ ] Add `.env` file support (e.g., `django-environ` or `python-decouple`)
- [ ] Add linting config (ruff/flake8) and pre-commit hooks

### Phase 3: Performance & Scalability
- [ ] Add Celery/Django-Q for background task processing (indexing, analysis)
- [ ] Add pagination to project/document listings
- [ ] Move ChromaDB storage to a dedicated directory
- [ ] Use `tempfile` for temporary file handling instead of `FileSystemStorage`
- [ ] Add caching for repeated LLM calls (e.g., tokenizer loading)
- [ ] Consider connection pooling for Ollama

### Phase 4: Features
- [ ] Implement image date/location extraction (currently only PDF text is analyzed)
- [ ] Add document annotation CRUD (model exists but no views/API)
- [ ] Add document tag management (model exists but no views/API)
- [ ] Add document search/filter UI
- [ ] Add bulk document upload
- [ ] Add document re-analysis capability
- [ ] Implement the `Project.knowledge()` method (currently `pass`)
- [ ] Add management commands for batch operations (re-index all, re-analyze all)
- [ ] Add export functionality (annotations, extracted metadata)

### Phase 5: Production Readiness
- [ ] Add Docker/docker-compose setup
- [ ] Switch to PostgreSQL for production
- [ ] Add proper static file serving (whitenoise or nginx)
- [ ] Add health check for Ollama connectivity
- [ ] Add monitoring/alerting for LLM failures
- [ ] Add API documentation (Swagger/OpenAPI via drf-spectacular)
- [ ] Add CORS configuration if frontend is separate

---

## Development Commands

```bash
# Setup virtual environment and install dependencies
make venv

# Run development server (port 8097)
make run

# Create and apply migrations
make make_migrations
make migrate

# Create superuser
make create_superuser

# Run Tests
make test
```

### Ollama Prerequisites
The following models must be pulled before running:
```bash
ollama pull llama3.2
ollama pull gemma3:4b
ollama pull mxbai-embed-large
```

### System Dependencies
- **Poppler** — required by `pdf2image` for PDF→image conversion
- **Tesseract OCR** — required by `pytesseract`
```bash
# macOS
brew install poppler tesseract
```

---

## Conventions

- **Models**: Django models in `intelligence/models.py` with explicit `objects = models.Manager()`
- **API**: DRF class-based views in `api.py`, serializers in `serializers.py`
- **Views**: Function-based Django views in `views.py` with crispy-forms
- **AI Workflows**: LangGraph `StateGraph` pattern with TypedDict states
- **LLM Structured Output**: Pydantic `BaseModel` for structured LLM responses
- **Vector Store**: ChromaDB with collection names following `project_{id}` convention
- **Logging**: `logging` module configured to `out.log` file (in `workflow.py` and `utils.py`)
- **Templates**: Django template inheritance with `includes/base.html` as base

