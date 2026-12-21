"""Semantic retrieval over completed Indico child chunks."""

import logging
import time

from typing import Any
from src.retrieval.retrieval_state import RetrievalState

from src.retrieval.metadata_filters import matches_metadata


logger = logging.getLogger(__name__)


def search_indico_children(
    child_collection: Any,
    embedder: Any,
    query: str,
    *,
    candidate_count: int = 30,
    retrieval_state: RetrievalState | None = None,
    quarantined_attachments: frozenset[str] = frozenset(),
    person: str | None = None,
    title: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve relevant Indico children using explicit E5 query embeddings."""

    if not query.strip() or candidate_count <= 0:
        return []

    total = (
        retrieval_state.indico_child_count
        if retrieval_state is not None
        else child_collection.count()
    )
    if total == 0:
        return []

    embedding_started = time.perf_counter()

    query_vector = embedder.embed_query([query])[0]

    # Retrieve a broad candidate pool before applying optional metadata
    # filters. This avoids using Chroma substring matching for names.
    logger.info(
        "SEMANTIC_STAGE source=indico stage=embedding "
        "elapsed=%.4fs",
        time.perf_counter() - embedding_started,
    )

    initial_pool = max(candidate_count * 5, 100)
    search_limit = initial_pool * 32

    if total is not None:
        search_limit = min(search_limit, total)

    requested = min(initial_pool, search_limit)

    results = []

    while True:
        vector_started = time.perf_counter()

        response = child_collection.query(
            query_embeddings=[query_vector],
            n_results=requested,
            where={"index_status": "complete"},
            include=["documents", "metadatas", "distances"],
        )

        logger.info(
            "SEMANTIC_STAGE source=indico "
            "stage=combined_vector_payload_query "
            "elapsed=%.4fs requested=%d returned=%d",
            time.perf_counter() - vector_started,
            requested,
            len(response["ids"][0]),
        )
        filtering_started = time.perf_counter()

        ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]

        results = []

        for child_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            if str(metadata.get("attachment_id", "")) in quarantined_attachments:
                continue

            if not matches_metadata(
                metadata,
                source="indico",
                person=person,
                title=title,
                date_from=date_from,
                date_to=date_to,
            ):
                continue

            results.append({
                **metadata,
                "document_id": child_id,
                "cleaned_text": document,
                "semantic_distance": float(distance),
                "retrieval_method": "semantic",
            })

            if len(results) >= candidate_count:
                logger.info(
                    "SEMANTIC_STAGE source=indico "
                    "stage=filtering elapsed=%.4fs selected=%d",
                    time.perf_counter() - filtering_started,
                    len(results),
                )

                return results

        logger.info(
            "SEMANTIC_STAGE source=indico stage=filtering "
            "elapsed=%.4fs selected=%d",
            time.perf_counter() - filtering_started,
            len(results),
        )

        if len(ids) < requested or requested >= search_limit:
            return results

        requested = min(search_limit, requested * 2)
