"""Select diverse metadata candidates with a bounded child budget."""

from typing import Any

from src.retrieval.metadata_filters import sort_contexts
from src.retrieval.metadata_ranking import metadata_ranking_score
from src.retrieval.persistent_metadata import PersistentMetadata


DEFAULT_METADATA_CANDIDATES = 10


def attachment_identity(
    metadata: dict[str, Any],
    source: str,
) -> tuple:
    """Return a source-specific attachment identity."""

    if source == "docdb":
        return (
            str(metadata.get("docdb_id", "")),
            str(metadata.get("docdb_version", "")),
            str(metadata.get("event_url", "")),
        )

    if source == "indico":
        return (
            str(metadata.get("attachment_id", "")),
        )

    raise ValueError(f"Unsupported source: {source}")


def rank_attachments(
    query: str,
    attachments: list[dict[str, Any]],
    *,
    source: str,
    sort_by: str = "relevance",
    existing_candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rank matching attachments using existing relevance signals."""

    evidence = {}

    for candidate in existing_candidates or []:
        identity = attachment_identity(candidate, source)

        evidence[identity] = evidence.get(identity, 0) + 1

    ranked = []

    for attachment in attachments:
        identity = attachment_identity(attachment, source)

        ranked.append({
            **attachment,
            "metadata_score": metadata_ranking_score(
                query,
                attachment,
                source=source,
            ),
            "retrieval_evidence": evidence.get(identity, 0),
        })

    ranked.sort(
        key=lambda item: (
            item["metadata_score"],
            item["retrieval_evidence"],
        ),
        reverse=True,
    )

    if sort_by != "relevance":
        ranked = sort_contexts(
            ranked,
            source=source,
            sort_by=sort_by,
        )

    return ranked


def make_child_id(
    parent: dict[str, Any],
    *,
    source: str,
    child_index: int = 0,
) -> str:
    """Construct the original indexed child ID."""

    if not 0 <= child_index < int(parent["child_count"]):
        raise ValueError("Invalid child index")

    parent_id = parent["parent_id"]

    if source == "docdb":
        docdb_id = parent["docdb_id"]
        version = parent["docdb_version"]

        return (
            f"docdb_child_{docdb_id}_v{version}_"
            f"{parent_id}_{child_index + 1}"
        )

    if source == "indico":
        return (
            f"indico_child_{parent_id}_{child_index + 1}"
        )

    raise ValueError(f"Unsupported source: {source}")


def select_metadata_child_ids(
    index: PersistentMetadata,
    query: str,
    attachments: list[dict[str, Any]],
    *,
    source: str,
    candidate_count: int = DEFAULT_METADATA_CANDIDATES,
    sort_by: str = "relevance",
    existing_candidates: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Select bounded candidates, prioritizing attachment diversity."""

    if candidate_count <= 0 or not attachments:
        return []

    ranked = rank_attachments(
        query,
        attachments,
        source=source,
        sort_by=sort_by,
        existing_candidates=existing_candidates,
    )

    id_field = (
        "attachment_key"
        if source == "docdb"
        else "attachment_id"
    )

    existing_ids = {
        candidate["document_id"]
        for candidate in existing_candidates or []
        if candidate.get("document_id")
    }

    evidence = {}

    for candidate in existing_candidates or []:
        identity = attachment_identity(candidate, source)

        evidence.setdefault(identity, []).append(candidate)

    selected = []
    selected_ids = set()
    selected_parents = set()
    parent_groups = []

    def add_candidate(parent, child_id):
        parent_key = (
            str(parent.get("docdb_id", "")),
            str(parent.get("docdb_version", "")),
            parent["parent_id"],
        )

        if (
            child_id in selected_ids
            or child_id in existing_ids
            or parent_key in selected_parents
        ):
            return False

        selected.append(child_id)
        selected_ids.add(child_id)
        selected_parents.add(parent_key)

        return True

    # First pass: one additional child per distinct attachment.
    for attachment in ranked:
        parents = index.get_attachment_parents(
            source=source,
            attachment_id=attachment[id_field],
        )

        if not parents:
            continue

        identity = attachment_identity(attachment, source)

        preferred_parents = {
            item.get("parent_id")
            for item in evidence.get(identity, [])
        }

        parents.sort(
            key=lambda parent: (
                parent["parent_id"] not in preferred_parents,
                parent["parent_id"],
            )
        )

        parent_groups.append(parents)

        for parent in parents:
            added = False

            for child_index in range(int(parent["child_count"])):
                child_id = make_child_id(
                    parent,
                    source=source,
                    child_index=child_index,
                )

                if add_candidate(parent, child_id):
                    added = True
                    break

            if added:
                break

        if len(selected) >= candidate_count:
            return selected

    # Second pass: fill unused slots from distinct parents,
    # distributing candidates across matching attachments.
    positions = [0] * len(parent_groups)

    while len(selected) < candidate_count:
        progress = False

        for group_index, parents in enumerate(parent_groups):
            while positions[group_index] < len(parents):
                parent = parents[positions[group_index]]
                positions[group_index] += 1

                added = False

                for child_index in range(
                    int(parent["child_count"])
                ):
                    child_id = make_child_id(
                        parent,
                        source=source,
                        child_index=child_index,
                    )

                    if add_candidate(parent, child_id):
                        added = True
                        progress = True
                        break

                if added:
                    break

            if len(selected) >= candidate_count:
                return selected

        if not progress:
            break

    return selected
