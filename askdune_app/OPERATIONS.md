# AskDUNE Operations Guide

## Serving architecture

AskDUNE uses a single FastAPI/Uvicorn application process
with bounded concurrent retrieval.

The validated full-scale configuration permits three
concurrent retrieval operations.

Do not increase application process counts without evaluating
model and index memory requirements.

## Development workflow

Use an isolated checkout and environment.

    source .venv/bin/activate
    source .env

Configure loopback binding and a dedicated development port.

    python cli.py serve

Stop foreground development processes using Ctrl+C.
Avoid broad process termination commands.

## Service monitoring

The managed deployment uses a user-level systemd service.

Read-only service inspection:

    systemctl --user is-active askdune.service
    systemctl --user status askdune.service
    journalctl --user -u askdune.service -n 100 --no-pager

Inspect the service working directory and Python environment
before maintenance.

## Readiness and statistics

    curl -fsS http://127.0.0.1:8000/api/health
    curl -fsS http://127.0.0.1:8000/api/stats

Readiness does not perform a live LLM generation request.

Full-scale startup may take several minutes depending on
filesystem performance and model initialization.

## Authentication

Production deployments must enforce approved authentication
and authorization requirements.

When an authentication reverse proxy is used, verify that
unauthorized users cannot bypass it through direct backend
connections or unprotected API endpoints.

## Production migration

Before deployment:

1. Record the current production commit and service configuration.
2. Securely back up the production environment file.
3. Preserve indexes, credentials and operational data.
4. Validate candidate code and dependencies.
5. Verify serving index paths and permissions.
6. Confirm authentication and network restrictions.
7. Prepare rollback instructions.

After deployment:

1. Wait for application readiness.
2. Verify retrieval statistics.
3. Test DocDB and Indico queries.
4. Test metadata-aware queries and source references.
5. Verify Markdown and mathematical rendering.
6. Confirm authentication and feedback collection.
7. Inspect startup and retrieval logs.

Retain previous serving indexes until validation is complete.

## Feedback maintenance

    python scripts/sync_feedback_to_sheets.py

Run synchronization from the configured application environment.

Scheduled synchronization should use a single-instance lock,
private logs and authorized service account credentials.

## Index maintenance

DocDB and Indico indexing workflows must remain independent.

- DocDB: OCR disabled.
- Indico: OCR enabled.

Set OCR configuration per indexing job.

Automated full-scale incremental indexing requires separate
implementation and validation.

An update must maintain consistency between semantic indexes,
active DocDB versions, persistent BM25 indexes, metadata and
Indico quarantine information.

Build and validate updated artifacts separately before
publishing them to the serving application.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Slow startup | Initialization logs and filesystem performance |
| Missing index | Configured paths and permissions |
| Empty retrieval | Corpus coverage and index consistency |
| LLM failure | Provider configuration and connectivity |
| Authentication failure | Proxy or application authentication |
| High memory usage | Process count and retrieval concurrency |
| Feedback failure | Storage permissions and synchronization logs |

## Security

Never commit populated environment files, credentials,
private document contents, indexes or operational logs.

Production changes require explicit authorization.
