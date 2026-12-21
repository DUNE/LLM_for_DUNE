# AskDUNE Installation and Configuration

## Prerequisites

- Python 3.11.
- uv or an equivalent environment manager.
- Authorized access to the selected LLM provider.
- DUNE DocDB and Indico access for indexing.
- Compatible populated retrieval indexes.
- Sufficient storage and memory for indexes and models.

## Installation

For a new development environment:

    cd askdune_app
    uv sync --locked --extra dev
    source .venv/bin/activate
    cp env.example .env
    chmod 600 .env

Alternatively, install dependencies using `requirements.txt`
in a dedicated virtual environment.

Development dependencies are listed in `requirements-dev.txt`.

Do not synchronize an environment used by a running production
service without an approved maintenance procedure.

## Environment configuration

Configure `.env` using `env.example` as the template.

    source .env

The environment file supports Bash exports and python-dotenv.
Never commit a populated `.env` file.

## Full-scale retrieval

| Variable | Purpose |
| --- | --- |
| `ASKDUNE_FULL_SCALE` | Enable full-scale retrieval |
| `DOCDB_INDEX_PATH` | DocDB ChromaDB index |
| `INDICO_INDEX_PATH` | Indico ChromaDB index |
| `DOCDB_BM25_INDEX_PATH` | DocDB keyword index |
| `INDICO_BM25_INDEX_PATH` | Indico keyword index |
| `METADATA_INDEX_PATH` | SQLite metadata database |
| `INDICO_QUARANTINE_PATH` | Indico quarantine information |
| `DOCDB_MANIFEST_COLLECTION` | Active DocDB version manifest |
| `EMBEDDING_MODEL` | Compatible embedding model |
| `RERANKER_MODEL` | Cross-encoder reranker |

All serving artifacts must exist and correspond to a
compatible, validated corpus snapshot.

The application does not build missing full-scale indexes
during startup.

## Validated retrieval parameters

    export ASKDUNE_FULL_SCALE=true
    export K_DOCS=10
    export DEFAULT_TOP_K=5
    export METADATA_CANDIDATE_COUNT=10
    export MAX_CONCURRENT_RETRIEVALS=3
    export ASKDUNE_ENABLE_DIAGNOSTICS=false

## Index separation

`PROD_DB_PATH` identifies the unified serving index when
full-scale retrieval is disabled.

`INDEXING_DB_PATH` identifies a separate indexing destination.

Never write indexing output into active serving indexes.

## LLM configuration

Configure `LLM_PROVIDER`, `LLM_MODEL`, `LLM_TEMPERATURE`
and `LLM_TOP_P`.

Provide the appropriate endpoint and credentials for the
selected Fermilab or Argonne service.

## Authentication

Application-managed Fermilab authentication uses:

- `ENABLE_AUTHENTICATION`
- `FERMILAB_CLIENT_ID`
- `FERMILAB_CLIENT_SECRET`
- `FERMILAB_REDIRECT_URI`
- `FERMILAB_SESSION_SECRET`
- `FERMILAB_SCOPE`

An approved authentication reverse proxy may alternatively
enforce authentication and authorization.

Verify that direct backend access cannot bypass the proxy.

## Feedback configuration

- `WEB_FEEDBACK_ENABLED`
- `WEB_FEEDBACK_DIR`
- `WEB_TEMP_FEEDBACK_ENABLED`
- `WEB_FEEDBACK_SHEETS_ENABLED`
- `CREDENTIALS_PATH`
- `SPREADSHEET_ID`

Google Sheets synchronization requires authorized credentials
and appropriate spreadsheet permissions.

## Model caches

On quota-limited systems, configure model and package caches
on storage with sufficient capacity.

Optional settings include `HF_HOME`, `TORCH_HOME`,
`XDG_CACHE_HOME` and `UV_CACHE_DIR`.

## Private development serving

Configure `.env` with:

    export HOST=127.0.0.1
    export PORT=8001
    export ENABLE_AUTHENTICATION=false

Then start the application:

    source .env
    python cli.py serve

For remote access, establish an SSH tunnel:

    ssh -N -L 8001:127.0.0.1:8001 YOUR_SSH_HOST

## Validation

    uv lock --check
    uv pip check
    python -m pytest tests/ -v

After starting the development application:

    curl -fsS http://127.0.0.1:8001/api/health
    curl -fsS http://127.0.0.1:8001/api/stats

Full-scale initialization may take several minutes.

Test representative queries separately because readiness
does not establish upstream LLM generation availability.

## Container deployment

Container configuration is retained in the repository.
Full-scale container deployment requires separate validation.
