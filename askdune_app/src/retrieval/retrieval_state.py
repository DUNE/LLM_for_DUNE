"""Cached retrieval state for a fixed database snapshot."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from src.indexing.docdb_versioned_store import get_all_active_versions


@dataclass(frozen=True)
class RetrievalState:
    """Lightweight, immutable state shared across retrieval requests."""

    docdb_child_count: int | None
    indico_child_count: int | None
    active_versions: Mapping[str, int]
    docdb_active_child_count: int | None = None
    indico_eligible_child_count: int | None = None

    @classmethod
    def from_metadata(
        cls,
        metadata_index,
        *,
        docdb_active_child_count: int,
        indico_eligible_child_count: int,
    ) -> "RetrievalState":
        active_versions = metadata_index.get_active_versions()

        if not active_versions:
            raise RuntimeError("No active DocDB versions found")

        return cls(
            docdb_child_count=None,
            indico_child_count=None,
            active_versions=MappingProxyType(dict(active_versions)),
            docdb_active_child_count=docdb_active_child_count,
            indico_eligible_child_count=indico_eligible_child_count,
        )

    @classmethod
    def load(
        cls,
        docdb_collection: Any,
        manifest_collection: Any,
        indico_collection: Any,
    ) -> "RetrievalState":
        """Load collection counts and active versions once."""

        docdb_count = docdb_collection.count()
        indico_count = indico_collection.count()
        active_versions = get_all_active_versions(
            manifest_collection
        )

        return cls(
            docdb_child_count=docdb_count,
            indico_child_count=indico_count,
            active_versions=MappingProxyType(
                dict(active_versions)
            ),
        )
