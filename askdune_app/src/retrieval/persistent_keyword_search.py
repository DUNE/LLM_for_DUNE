"""Retrieve DocDB child payloads using persistent BM25."""

import logging
import time

from typing import Any, Mapping

from src.retrieval.persistent_bm25 import PersistentBM25


logger = logging.getLogger(__name__)


def search_persistent_docdb_children(
    index: PersistentBM25,
    collection: Any,
    query: str,
    *,
    active_versions: Mapping[str, int],
    candidate_count: int = 30,
) -> list[dict[str, Any]]:
    """Retrieve ranked active DocDB children."""

    scoring_started = time.perf_counter()

    ranked = index.search(
        query,
        candidate_count=candidate_count,
    )

    logger.info(
        "BM25_STAGE source=docdb stage=scoring "
        "elapsed=%.4fs candidates=%d",
        time.perf_counter() - scoring_started,
        len(ranked),
    )

    if not ranked:
        return []

    child_ids = [
        item["document_id"] for item in ranked
    ]

    payload_started = time.perf_counter()

    batch = collection.get(
        ids=child_ids,
        include=["documents", "metadatas"],
    )

    logger.info(
        "BM25_STAGE source=docdb stage=payload_fetch "
        "elapsed=%.4fs requested=%d returned=%d",
        time.perf_counter() - payload_started,
        len(child_ids),
        len(batch["ids"]),
    )

    records = {
        child_id: (document, metadata)
        for child_id, document, metadata in zip(
            batch["ids"],
            batch["documents"],
            batch["metadatas"],
        )
    }

    results = []

    for item in ranked:
        child_id = item["document_id"]

        if child_id not in records:
            raise RuntimeError(
                f"BM25 child missing from Chroma: {child_id}"
            )

        document, metadata = records[child_id]

        if not metadata or not document:
            raise RuntimeError(
                f"Missing BM25 child payload: {child_id}"
            )

        docdb_id = str(metadata.get("docdb_id", ""))
        version = int(metadata.get("docdb_version", -1))

        if active_versions.get(docdb_id) != version:
            raise RuntimeError(
                f"BM25 snapshot contains inactive child: {child_id}"
            )

        results.append({
            **metadata,
            "source": "docdb",
            "document_id": child_id,
            "cleaned_text": document,
            "bm25_score": item["bm25_score"],
            "retrieval_method": "keyword",
        })

    return results


def search_persistent_indico_children(
    index: PersistentBM25,
    collection: Any,
    query: str,
    *,
    candidate_count: int = 30,
    person: str | None = None,
    title: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    quarantined_attachments: frozenset[str] = frozenset(),
    batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Retrieve ranked eligible Indico children using persistent BM25."""

    from contextlib import closing
    from src.retrieval.metadata_filters import matches_metadata

    if candidate_count <= 0 or not query.strip():
        return []

    results = []

    with closing(
        index.iter_ranked_batches(
            query,
            batch_size=batch_size,
        )
    ) as batches:

        scoring_started = time.perf_counter()

        for ranked in batches:

            logger.info(
                "BM25_STAGE source=indico stage=ranked_batch "
                "elapsed=%.4fs candidates=%d",
                time.perf_counter() - scoring_started,
                len(ranked),
            )

            child_ids = [
                item["document_id"]
                for item in ranked
            ]

            payload_started = time.perf_counter()

            batch = collection.get(
                ids=child_ids,
                include=["documents", "metadatas"],
            )

            logger.info(
                "BM25_STAGE source=indico stage=payload_fetch "
                "elapsed=%.4fs requested=%d returned=%d",
                time.perf_counter() - payload_started,
                len(child_ids),
                len(batch["ids"]),
            )

            records = {
                child_id: (document, metadata)
                for child_id, document, metadata in zip(
                    batch["ids"],
                    batch["documents"],
                    batch["metadatas"],
                )
            }

            for item in ranked:

                child_id = item["document_id"]

                if child_id not in records:
                    raise RuntimeError(
                        f"Indico BM25 child missing: {child_id}"
                    )

                document, metadata = records[child_id]

                if metadata is None or document is None:
                    raise RuntimeError(
                        f"Missing Indico BM25 payload: {child_id}"
                    )

                if metadata.get("index_status") != "complete":
                    raise RuntimeError(
                        f"Indico BM25 child is not complete: {child_id}"
                    )

                attachment_id = str(
                    metadata.get("attachment_id", "")
                )

                if attachment_id in quarantined_attachments:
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
                    "bm25_score": item["bm25_score"],
                    "retrieval_method": "keyword",
                })

                if len(results) >= candidate_count:
                    return results

            scoring_started = time.perf_counter()

    return results
