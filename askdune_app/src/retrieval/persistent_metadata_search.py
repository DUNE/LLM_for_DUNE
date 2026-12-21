"""Retrieve bounded metadata candidates from Chroma."""

from typing import Any

from src.retrieval.metadata_filters import matches_metadata
from src.retrieval.persistent_metadata import PersistentMetadata

from src.retrieval.metadata_attachment_ranking import (
    select_metadata_child_ids,
)


def search_persistent_metadata_children(
    index: PersistentMetadata,
    collection: Any,
    query: str,
    *,
    source: str,
    candidate_count: int = 10,
    person: str | None = None,
    title: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: str = "relevance",
    existing_candidates: list[dict[str, Any]] | None = None,
    verified_attachments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Find diverse metadata candidates and fetch their text."""

    if source not in ("docdb", "indico"):
        raise ValueError(f"Unsupported source: {source}")

    if candidate_count <= 0:
        return []

    filters = {
        "person": person,
        "title": title,
        "date_from": date_from,
        "date_to": date_to,
    }

    if verified_attachments is not None:
        attachments = verified_attachments
    else:
        if not any(v is not None for v in filters.values()):
            return []

        attachments = index.search_attachments(
            source=source,
            **filters,
        )

    if not attachments:
        return []

    child_ids = select_metadata_child_ids(
        index,
        query,
        attachments,
        source=source,
        candidate_count=candidate_count,
        sort_by=sort_by,
        existing_candidates=existing_candidates,
    )

    if not child_ids:
        return []

    batch = collection.get(
        ids=child_ids,
        include=["documents", "metadatas"],
    )

    records = {
        child_id: (document, metadata)
        for child_id, document, metadata in zip(
            batch["ids"],
            batch["documents"],
            batch["metadatas"],
        )
    }

    missing = set(child_ids) - set(records)

    if missing:
        raise RuntimeError(
            f"{source}: metadata index references "
            f"{len(missing)} missing children"
        )

    active_versions = (
        index.get_active_versions()
        if source == "docdb"
        else {}
    )

    verified_identities = None

    if verified_attachments is not None:
        from src.retrieval.metadata_attachment_ranking import (
            attachment_identity,
        )

        verified_identities = {
            attachment_identity(record, source)
            for record in verified_attachments
        }

    results = []

    for child_id in child_ids:
        document, metadata = records[child_id]

        if not metadata or not document:
            raise RuntimeError(
                f"Missing child payload: {child_id}"
            )

        if source == "docdb":
            docdb_id = str(metadata.get("docdb_id", ""))
            version = int(metadata.get("docdb_version", -1))

            if active_versions.get(docdb_id) != version:
                raise RuntimeError(
                    f"Inactive DocDB child: {child_id}"
                )

        if not matches_metadata(
            metadata,
            source=source,
            **filters,
        ):
            raise RuntimeError(
                f"Metadata snapshot mismatch: {child_id}"
            )

        if verified_identities is not None:
            identity = attachment_identity(metadata, source)

            if identity not in verified_identities:
                raise RuntimeError(
                    f"Verified attachment mismatch: {child_id}"
                )

        results.append({
            **metadata,
            "source": source,
            "document_id": child_id,
            "cleaned_text": document,
            "retrieval_method": "metadata",
        })

    return results
