"""Direct child-ID reconstruction for fixed retrieval snapshots."""

import logging
import time
from typing import Any, Mapping

from src.retrieval.persistent_metadata import PersistentMetadata
from src.retrieval.metadata_attachment_ranking import make_child_id
from src.retrieval.docdb_parent_reconstruction import reconstruct_parent
from src.retrieval.parent_reconstruction import reconstruct_parent_context


logger = logging.getLogger(__name__)


def _fetch_parent_children(
    collection: Any,
    parent: dict[str, Any],
    matched_child: dict[str, Any],
    *,
    source: str,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Fetch exact parent children without metadata-filtered queries."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    parent_id = str(parent["parent_id"])
    child_count = int(parent["child_count"])

    if child_count <= 0:
        raise ValueError(
            f"Invalid child count for parent {parent_id}"
        )

    if int(matched_child["child_count"]) != child_count:
        raise ValueError(
            f"Child count mismatch for parent {parent_id}"
        )

    child_ids = [
        make_child_id(
            parent,
            source=source,
            child_index=i,
        )
        for i in range(child_count)
    ]

    matched_index = int(matched_child["child_index"])

    if not 0 <= matched_index < child_count:
        raise ValueError(
            f"Invalid matched child index for {parent_id}"
        )

    if matched_child["document_id"] != child_ids[matched_index]:
        raise ValueError(
            f"Matched child ID mismatch for {parent_id}"
        )

    start = time.perf_counter()
    records = {}

    for offset in range(0, child_count, batch_size):

        batch_ids = child_ids[offset:offset + batch_size]

        result = collection.get(
            ids=batch_ids,
            include=["documents", "metadatas"],
        )

        ids = result["ids"]
        documents = result["documents"]
        metadatas = result["metadatas"]

        if documents is None or metadatas is None:
            raise ValueError(
                f"Missing child payloads for {parent_id}"
            )

        if not (
            len(ids) == len(documents) == len(metadatas)
        ):
            raise ValueError(
                f"Inconsistent payload lengths for {parent_id}"
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate child IDs for {parent_id}"
            )

        if set(ids) != set(batch_ids):
            missing = set(batch_ids) - set(ids)
            unexpected = set(ids) - set(batch_ids)

            raise ValueError(
                f"Parent {parent_id}: "
                f"missing={len(missing)}, "
                f"unexpected={len(unexpected)} children"
            )

        for record_id, text, metadata in zip(
            ids, documents, metadatas
        ):
            if metadata is None or not isinstance(text, str):
                raise ValueError(
                    f"Missing payload for child {record_id}"
                )

            records[record_id] = {
                **metadata,
                "document_id": record_id,
                "cleaned_text": text,
            }

    # Chroma does not guarantee requested ID ordering.
    siblings = [
        records[child_id]
        for child_id in child_ids
    ]

    for expected_index, sibling in enumerate(siblings):

        if str(sibling["parent_id"]) != parent_id:
            raise ValueError(
                f"Inconsistent parent ID for {parent_id}"
            )

        if int(sibling["child_index"]) != expected_index:
            raise ValueError(
                f"Inconsistent child ordering for {parent_id}"
            )

        if int(sibling["child_count"]) != child_count:
            raise ValueError(
                f"Inconsistent child count for {parent_id}"
            )

    logger.info(
        "Parent child fetch: source=%s parent=%s "
        "children=%d elapsed=%.4fs",
        source,
        parent_id,
        child_count,
        time.perf_counter() - start,
    )

    return siblings


def reconstruct_persistent_docdb_parent(
    collection: Any,
    metadata_index: PersistentMetadata,
    matched_child: dict[str, Any],
    *,
    active_versions: Mapping[str, int],
) -> dict[str, Any]:
    """Reconstruct an active DocDB parent using exact child IDs."""

    start = time.perf_counter()

    docdb_id = str(matched_child["docdb_id"])
    parent_id = str(matched_child["parent_id"])
    version = int(matched_child["docdb_version"])

    active_version = active_versions.get(docdb_id)

    if active_version is None or version != active_version:
        raise ValueError(
            f"DocDB {docdb_id}: child version {version} "
            f"is not active (active version: {active_version})"
        )

    parent_record = metadata_index.get_docdb_parent(
        docdb_id=docdb_id,
        docdb_version=version,
        parent_id=parent_id,
    )

    if parent_record is None:
        raise ValueError(
            f"Active DocDB parent missing from metadata: {parent_id}"
        )

    logger.info(
        "Parent metadata lookup: source=docdb parent=%s "
        "children=%d elapsed=%.4fs",
        parent_id,
        parent_record["child_count"],
        time.perf_counter() - start,
    )

    siblings = _fetch_parent_children(
        collection,
        parent_record,
        matched_child,
        source="docdb",
    )

    for sibling in siblings:
        if (
            str(sibling["docdb_id"]) != docdb_id
            or int(sibling["docdb_version"]) != version
            or str(sibling["event_url"]) != parent_record["event_url"]
        ):
            raise ValueError(
                f"Inconsistent DocDB child metadata: {parent_id}"
            )

    # Preserve the original reconstruction implementation.
    parent = reconstruct_parent(siblings)

    if parent["document_id"] != parent_id:
        raise ValueError(
            "Reconstructed DocDB parent has inconsistent ID"
        )

    logger.info(
        "Parent reconstruction complete: source=docdb "
        "parent=%s elapsed=%.4fs",
        parent_id,
        time.perf_counter() - start,
    )

    return parent


def reconstruct_persistent_indico_parent(
    collection: Any,
    metadata_index: PersistentMetadata,
    matched_child: dict[str, Any],
    *,
    quarantined_attachments: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Reconstruct an eligible Indico parent using exact child IDs."""

    start = time.perf_counter()

    parent_id = str(matched_child.get("parent_id") or "")
    indico_id = str(matched_child.get("indico_id") or "")
    attachment_id = str(
        matched_child.get("attachment_id") or ""
    )

    if not parent_id or not indico_id or not attachment_id:
        raise ValueError(
            "Missing Indico parent, event or attachment identity"
        )

    if attachment_id in quarantined_attachments:
        raise ValueError(
            f"Quarantined Indico attachment: {attachment_id}"
        )

    if matched_child.get("index_status") != "complete":
        raise ValueError(
            f"Incomplete Indico child: {parent_id}"
        )

    parent_record = metadata_index.get_indico_parent(
        parent_id=parent_id,
        indico_id=indico_id,
    )

    if parent_record is None:
        raise ValueError(
            f"Eligible Indico parent missing: {parent_id}"
        )

    if parent_record["attachment_id"] != attachment_id:
        raise ValueError(
            f"Indico attachment mismatch: {parent_id}"
        )

    logger.info(
        "Parent metadata lookup: source=indico parent=%s "
        "children=%d elapsed=%.4fs",
        parent_id,
        parent_record["child_count"],
        time.perf_counter() - start,
    )

    siblings = _fetch_parent_children(
        collection,
        parent_record,
        matched_child,
        source="indico",
    )

    for sibling in siblings:
        if (
            str(sibling["indico_id"]) != indico_id
            or str(sibling["attachment_id"]) != attachment_id
            or sibling.get("index_status") != "complete"
        ):
            raise ValueError(
                f"Inconsistent Indico child metadata: {parent_id}"
            )

    # Preserve the original reconstruction implementation.
    parent = reconstruct_parent_context(
        siblings,
        source="indico",
    )

    logger.info(
        "Parent reconstruction complete: source=indico "
        "parent=%s elapsed=%.4fs",
        parent_id,
        time.perf_counter() - start,
    )

    return parent
