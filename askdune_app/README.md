# AskDUNE Application

AskDUNE is a FastAPI-based retrieval-augmented generation
application for DUNE DocDB and Indico documentation.

## Architecture

The unified retrieval backend supports a unified ChromaDB
index and a full-scale configuration with separate source indexes.

| Component | Implementation |
| --- | --- |
| Semantic retrieval | ChromaDB |
| Keyword retrieval | Persistent compact BM25 |
| Metadata retrieval | SQLite |
| Embeddings | intfloat/e5-small-v2 |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Answer generation | Configurable LLM provider |
| Web application | FastAPI and Uvicorn |
| Mathematical rendering | MathJax |
| HTML sanitization | DOMPurify |

The retrieval pipeline combines semantic and keyword candidates,
applies metadata constraints, reranks candidates and reconstructs
parent contexts with normalized source references.

DocDB retrieval uses active document versions.
Indico retrieval incorporates eligibility and quarantine information.

## Validated full-scale configuration

    export ASKDUNE_FULL_SCALE=true
    export K_DOCS=10
    export DEFAULT_TOP_K=5
    export METADATA_CANDIDATE_COUNT=10
    export MAX_CONCURRENT_RETRIEVALS=3
    export ASKDUNE_ENABLE_DIAGNOSTICS=false

Concurrency refers to simultaneous retrieval operations within
one application process, not multiple Uvicorn worker processes.

## Installation

For a new development environment:

    git clone https://github.com/DUNE/LLM_for_DUNE.git
    cd LLM_for_DUNE/askdune_app
    uv sync --locked --extra dev
    cp env.example .env
    chmod 600 .env

Configure authorized credentials and valid index paths in `.env`.

    source .venv/bin/activate
    source .env

Populated serving indexes are not distributed with the repository.

## Private development server

Configure the following settings in `.env`:

    export HOST=127.0.0.1
    export PORT=8001
    export ENABLE_AUTHENTICATION=false

Start the application:

    source .env
    python cli.py serve

Open http://127.0.0.1:8001/ locally or through an SSH tunnel.

Never expose an authentication-disabled development server
to an untrusted network.

## Authentication

The application supports Fermilab OIDC authentication.
An approved authentication reverse proxy may alternatively
enforce authentication and authorization.

Direct backend access must not bypass the authentication proxy.

## Application endpoints

| Endpoint | Purpose |
| --- | --- |
| `/` | Web interface |
| `/api/search` | Search and answer generation |
| `/api/health` | Application readiness |
| `/api/stats` | Retrieval statistics |

The health endpoint does not issue a live LLM generation request.

## Feedback

The application supports local feedback collection and
synchronization to an authorized Google spreadsheet.

## Project layout

| Location | Responsibility |
| --- | --- |
| `main.py` | FastAPI application |
| `cli.py` | Command-line interface |
| `config.py` | Application configuration |
| `env.example` | Environment template |
| `src/api/` | LLM clients |
| `src/auth/` | Authentication |
| `src/extractors/` | Document extraction |
| `src/indexing/` | Document indexing |
| `src/retrieval/` | Unified retrieval |
| `src/core/` | Document processing |
| `src/analytics/` | Analysis utilities |
| `scripts/` | Indexing and maintenance |
| `templates/` | Web interface |
| `static/` | Static web assets |
| `tests/` | Unit tests |

The separate Slack integration retains legacy retrieval components
and is not part of the validated full-scale web-serving workflow.

## Testing

    python -m pytest tests/ -v

## Documentation

- [Installation](INSTALL.md)
- [Operations](OPERATIONS.md)
- [Indexing scripts](scripts/README.md)
- [Retrieval architecture](src/retrieval/README.md)
- [Extraction](src/extractors/README.md)
- [Indexing internals](src/indexing/README.md)
- [Core processing](src/core/README.md)
- [Analytics](src/analytics/README.md)

Fresh-environment installation and full-scale container deployment
require separate runtime validation.
