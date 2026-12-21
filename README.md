# AskDUNE

AskDUNE is a retrieval-augmented generation (RAG) application
for the Deep Underground Neutrino Experiment (DUNE).

It provides natural-language access to scientific and technical
documentation from DUNE DocDB and Indico, generating answers
with references to relevant source documents.

## Features

- Full-scale DocDB and Indico retrieval.
- Parent-child document indexing.
- Hybrid semantic and persistent BM25 keyword search.
- Metadata-aware retrieval and direct metadata lookup.
- Cross-encoder reranking.
- Concurrent request handling.
- Fermilab and Argonne LLM integration.
- Fermilab-authenticated web access.
- Markdown and mathematical equation rendering.
- User feedback collection.

## Repository structure

| Directory | Description |
| --- | --- |
| `askdune_app/` | Main application, retrieval, indexing and web interface |
| `BALSAM/` | HPC job submission and workflow orchestration |

## Documentation

- [Application overview](askdune_app/README.md)
- [Installation](askdune_app/INSTALL.md)
- [Operations](askdune_app/OPERATIONS.md)
- [Retrieval architecture](askdune_app/src/retrieval/README.md)
- [Indexing scripts](askdune_app/scripts/README.md)
- [HPC workflows](BALSAM/README.md)

## Development status

The full-scale retrieval backend has undergone functional,
retrieval-quality and concurrent-request validation in an
isolated development environment.

Production deployment and automated incremental indexing
are separate operational activities.

## Security

Never commit credentials, private document contents,
populated indexes, operational logs or private research data.

Access to DUNE documentation and LLM services requires
appropriate authorization.
