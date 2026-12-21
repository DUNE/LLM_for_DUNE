"""Two-stage semantic retrieval over active DocDB children."""

import re
import logging
import time

from typing import Any

from src.retrieval.retrieval_state import RetrievalState
from src.indexing.docdb_versioned_store import get_all_active_versions


logger = logging.getLogger(__name__)


CHILD_ID_PATTERN = re.compile(
    r"^docdb_child_(\d+)_v(\d+)_(.+)_(\d+)$"
)


def search_docdb_children(
    child_collection: Any,
    manifest_collection: Any,
    query: str,
    *,
    candidate_count: int = 30,
    embedder: Any = None,
    retrieval_state: RetrievalState | None = None,
) -> list[dict[str, Any]]:

    """Filter candidate IDs before fetching document payloads."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")

    active_versions = (
        retrieval_state.active_versions
        if retrieval_state is not None
        else get_all_active_versions(manifest_collection)
    )

    if not active_versions:
        return []

    total_children = (
        retrieval_state.docdb_child_count
        if retrieval_state is not None
        else child_collection.count()
    )

    if total_children == 0:
        return []

    initial_pool = candidate_count * 4
    search_limit = initial_pool * 32

    if total_children is not None:
        search_limit = min(search_limit, total_children)

    requested = min(initial_pool, search_limit)

    embedding_started = time.perf_counter()

    query_input = (
        {"query_embeddings": [embedder.embed_query([query])[0]]}
        if embedder is not None
        else {"query_texts": [query]}
    )

    logger.info(
        "SEMANTIC_STAGE source=docdb stage=embedding "
        "elapsed=%.4fs",
        time.perf_counter() - embedding_started,
    )

    selected = []
    seen = set()

    while True:

        # Stage 1: retrieve only IDs and distances.
        vector_started = time.perf_counter()

        results = child_collection.query(
            **query_input,
            n_results=requested,
            include=["distances"],
        )

        logger.info(
            "SEMANTIC_STAGE source=docdb stage=vector_query "
            "elapsed=%.4fs requested=%d returned=%d",
            time.perf_counter() - vector_started,
            requested,
            len(results["ids"][0]),
        )
        filtering_started = time.perf_counter()

        for record_id, distance in zip(
            results["ids"][0],
            results["distances"][0],
        ):

            if record_id in seen:
                continue

            seen.add(record_id)

            match = CHILD_ID_PATTERN.fullmatch(record_id)

            if match is None:
                raise ValueError(
                    f"Unexpected child ID: {record_id}"
                )

            docdb_id = match.group(1)
            version = int(match.group(2))

            if active_versions.get(docdb_id) != version:
                continue

            selected.append((record_id, float(distance)))

            if len(selected) >= candidate_count:
                break

        logger.info(
            "SEMANTIC_STAGE source=docdb stage=filtering "
            "elapsed=%.4fs selected=%d",
            time.perf_counter() - filtering_started,
            len(selected),
        )

        if len(selected) >= candidate_count:
            break

        if (
            len(results["ids"][0]) < requested
            or requested >= search_limit
        ):
            break

        requested = min(search_limit, requested * 2)

    if not selected:
        return []

    # Stage 2: fetch only the selected active candidates.
    selected_ids = [record_id for record_id, _ in selected]

    payload_started = time.perf_counter()

    payload = child_collection.get(
        ids=selected_ids,
        include=["documents", "metadatas"],
    )

    logger.info(
        "SEMANTIC_STAGE source=docdb stage=payload_fetch "
        "elapsed=%.4fs requested=%d returned=%d",
        time.perf_counter() - payload_started,
        len(selected_ids),
        len(payload["ids"]),
    )

    records = {
        record_id: (text, metadata)
        for record_id, text, metadata in zip(
            payload["ids"],
            payload["documents"],
            payload["metadatas"],
        )
    }

    candidates = []

    # Preserve original semantic ranking.
    for record_id, distance in selected:

        if record_id not in records:
            raise ValueError(
                f"Missing selected child: {record_id}"
            )

        text, metadata = records[record_id]

        docdb_id = str(metadata.get("docdb_id", ""))
        version = int(metadata.get("docdb_version", -1))

        match = CHILD_ID_PATTERN.fullmatch(record_id)

        if (
            docdb_id != match.group(1)
            or version != int(match.group(2))
            or active_versions.get(docdb_id) != version
        ):
            raise ValueError(
                f"Inconsistent version metadata: {record_id}"
            )

        candidates.append({
            **metadata,
            "document_id": record_id,
            "cleaned_text": text,
            "semantic_distance": distance,
            "retrieval_method": "semantic",
        })

    return candidates
