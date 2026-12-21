"""Unified experimental retrieval across DocDB and Indico."""

import logging
import time

from typing import Any
import re
from urllib.parse import urlsplit

from src.retrieval.query_intent import interpret_query
from src.retrieval.metadata_filters import sort_contexts
from src.retrieval.child_semantic_search import search_docdb_children
from src.retrieval.child_semantic_search_optimized import (
    search_docdb_children as search_docdb_children_optimized,
)
from src.retrieval.child_keyword_search import search_docdb_children_bm25
from src.retrieval.indico_semantic_search import search_indico_children
from src.retrieval.indico_keyword_search import (
    IndicoBM25Cache,
    search_indico_children_bm25,
)
from src.retrieval.hybrid_reranker import (
    merge_child_candidates,
    rerank_child_candidates,
)
from src.retrieval.metadata_filters import matches_metadata
from src.retrieval.metadata_candidate_search import search_metadata_children
from src.retrieval.persistent_metadata import PersistentMetadata
from src.retrieval.persistent_bm25 import PersistentBM25
from src.retrieval.persistent_metadata_search import (
    search_persistent_metadata_children,
)
from src.retrieval.persistent_keyword_search import (
    search_persistent_docdb_children,
    search_persistent_indico_children,
)
from src.retrieval.metadata_attachment_ranking import (
    attachment_identity,
)
from src.retrieval.retrieval_state import RetrievalState
from src.retrieval.metadata_ranking import (
    metadata_ranking_score,
)
from src.retrieval.docdb_retriever import reconstruct_active_parent
from src.retrieval.indico_parent_reconstruction import reconstruct_indico_parent
from src.retrieval.persistent_parent_reconstruction import (
    reconstruct_persistent_docdb_parent,
    reconstruct_persistent_indico_parent,
)


logger = logging.getLogger(__name__)


def normalize_reference_url(value: Any) -> str:
    """Return a plain HTTP(S) URL from a stored URL or Markdown link."""
    raw = str(value or "").strip()

    # Markdown link: [description](https://example.org/file.pdf)
    if raw.startswith("[") and "](" in raw and raw.endswith(")"):
        raw = raw.split("](", 1)[1][:-1]

    # Undo Markdown escaping of URL query parameters.
    raw = raw.replace(chr(92) + "&", "&")

    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""

    return raw


def search_unified_parent_contexts(
    docdb_collection: Any,
    manifest_collection: Any,
    indico_collection: Any,
    embedder: Any,
    query: str,
    reranker: Any,
    *,
    candidate_count: int = 30,
    top_k: int = 5,
    max_references: int = 5,
    person: str | None = None,
    title: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: str | None = None,
    persistent_metadata: PersistentMetadata | None = None,
    persistent_bm25: PersistentBM25 | None = None,
    retrieval_state: RetrievalState | None = None,
    metadata_candidate_count: int = 10,
    indico_bm25_cache: IndicoBM25Cache | None = None,
    persistent_indico_bm25: PersistentBM25 | None = None,
    quarantined_attachments: frozenset[str] = frozenset(),
    hybrid_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Search both sources, rerank jointly, and reconstruct selected parents."""

    retrieval_started = time.perf_counter()
    stage_started = retrieval_started

    def log_stage(stage, count=None):
        nonlocal stage_started
        now = time.perf_counter()
        logger.info(
            "RETRIEVAL_STAGE stage=%s elapsed=%.4fs "
            "candidates=%s cumulative=%.4fs",
            stage,
            now - stage_started,
            count if count is not None else "-",
            now - retrieval_started,
        )
        stage_started = time.perf_counter()

    logger.info("RETRIEVAL_START")

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")
    if sort_by is None:
        sort_by = interpret_query(query)["sort_by"]

    if candidate_count <= 0 or top_k <= 0 or max_references <= 0:
        raise ValueError("Retrieval limits must be positive")

    hybrid_mode = hybrid_metadata is not None
    verified_records = {}

    if hybrid_mode:
        if persistent_metadata is None:
            raise RuntimeError(
                "Hybrid retrieval requires persistent metadata"
            )

        sort_by = "relevance"
        max_references = min(max_references, 3)

        for source in ("docdb", "indico"):
            records = hybrid_metadata.get(source, [])

            verified_records[source] = {
                attachment_identity(record, source): record
                for record in records
                if source != "indico"
                or str(record["attachment_id"])
                not in quarantined_attachments
            }

    log_stage("query_validation")

    if retrieval_state is not None:
        docdb_semantic = search_docdb_children_optimized(
            docdb_collection,
            manifest_collection,
            query,
            candidate_count=candidate_count,
            embedder=embedder,
            retrieval_state=retrieval_state,
        )
    else:
        docdb_semantic = search_docdb_children(
            docdb_collection,
            manifest_collection,
            query,
            candidate_count=candidate_count,
            embedder=embedder,
        )
    log_stage("docdb_semantic", len(docdb_semantic))

    if persistent_bm25 is not None:
        if retrieval_state is None:
            raise ValueError(
                "Persistent BM25 requires cached retrieval state"
            )

        docdb_keyword = search_persistent_docdb_children(
            persistent_bm25,
            docdb_collection,
            query,
            active_versions=retrieval_state.active_versions,
            candidate_count=candidate_count,
        )
    else:
        docdb_keyword = search_docdb_children_bm25(
            docdb_collection,
            manifest_collection,
            query,
            candidate_count=candidate_count,
        )

    log_stage("docdb_bm25", len(docdb_keyword))

    indico_semantic = search_indico_children(
        indico_collection,
        embedder,
        query,
        candidate_count=candidate_count,
        retrieval_state=retrieval_state,
        quarantined_attachments=quarantined_attachments,
    )
    log_stage("indico_semantic", len(indico_semantic))

    if persistent_indico_bm25 is not None:
        indico_keyword = search_persistent_indico_children(
            persistent_indico_bm25,
            indico_collection,
            query,
            candidate_count=candidate_count,
            quarantined_attachments=quarantined_attachments,
        )
    else:
        indico_keyword = search_indico_children_bm25(
            indico_collection,
            query,
            candidate_count=candidate_count,
            cache=indico_bm25_cache,
            quarantined_attachments=quarantined_attachments,
        )

    log_stage("indico_bm25", len(indico_keyword))

    semantic = [
        {**child, "source": "docdb"} for child in docdb_semantic
    ] + [
        {**child, "source": "indico"} for child in indico_semantic
    ]
    keyword = [
        {**child, "source": "docdb"} for child in docdb_keyword
    ] + [
        {**child, "source": "indico"} for child in indico_keyword
    ]

    # Apply metadata constraints only when explicitly supplied.
    # Otherwise, all eligible physics content remains searchable.
    if any(value is not None for value in (
        person, title, date_from, date_to
    )):
        semantic = [
            child for child in semantic
            if matches_metadata(
                child,
                source=child["source"],
                person=person,
                title=title,
                date_from=date_from,
                date_to=date_to,
            )
        ]
        keyword = [
            child for child in keyword
            if matches_metadata(
                child,
                source=child["source"],
                person=person,
                title=title,
                date_from=date_from,
                date_to=date_to,
            )
        ]

    # Independent metadata search is strictly conditional.
    log_stage(
        "candidate_tagging_and_filtering",
        len(semantic) + len(keyword),
    )

    metadata_candidates = []

    if any(value is not None for value in (
        person, title, date_from, date_to
    )):
        filters = {
            "person": person,
            "title": title,
            "date_from": date_from,
            "date_to": date_to,
        }

        if persistent_metadata is not None:
            for source, collection in (
                ("docdb", docdb_collection),
                ("indico", indico_collection),
            ):
                existing_candidates = [
                    child
                    for child in semantic + keyword
                    if child["source"] == source
                ]

                metadata_candidates.extend(
                    search_persistent_metadata_children(
                        persistent_metadata,
                        collection,
                        query,
                        source=source,
                        candidate_count=metadata_candidate_count,
                        sort_by=sort_by,
                        existing_candidates=existing_candidates,
                        **filters,
                    )
                )
        else:
            metadata_candidates.extend(
                search_metadata_children(
                    docdb_collection,
                    source="docdb",
                    manifest_collection=manifest_collection,
                    **filters,
                )
            )

            metadata_candidates.extend(
                search_metadata_children(
                    indico_collection,
                    source="indico",
                    **filters,
                )
            )

    if hybrid_mode:
        for source, collection in (
            ("docdb", docdb_collection),
            ("indico", indico_collection),
        ):
            existing_candidates = [
                child for child in semantic + keyword
                if child["source"] == source
            ]

            candidates = search_persistent_metadata_children(
                persistent_metadata,
                collection,
                query,
                source=source,
                candidate_count=metadata_candidate_count,
                sort_by="relevance",
                existing_candidates=existing_candidates,
                verified_attachments=list(
                    verified_records[source].values()
                ),
            )

            metadata_candidates.extend(candidates)

            log_stage(
                f"hybrid_{source}_metadata",
                len(candidates),
            )

    log_stage("metadata_search", len(metadata_candidates))

    merged = merge_child_candidates(
        semantic,
        keyword + metadata_candidates,
    )
    if hybrid_mode:
        merged = [
            child for child in merged
            if child["source"] != "indico"
            or str(child.get("attachment_id", ""))
            not in quarantined_attachments
        ]

        for child in merged:
            source = child["source"]

            record = verified_records[source].get(
                attachment_identity(child, source)
            )

            child["verified_person_match"] = (
                record is not None
            )

            child["verified_person_record"] = record

    log_stage("candidate_merging", len(merged))

    ranked = rerank_child_candidates(query, merged, reranker)

    log_stage("cross_encoder_reranking", len(ranked))

    for child in ranked:
        bonus = metadata_ranking_score(
            query,
            child,
            source=child["source"],
        )
        if hybrid_mode:
            record = child.get("verified_person_record")

            if record is not None:
                if child["source"] == "indico":
                    bonus += 0.5
                else:
                    author_count = max(
                        1, int(record.get("author_count", 1))
                    )
                    bonus += 0.5 / author_count ** 0.5

        child["metadata_score"] = bonus
        child["combined_score"] = child["reranker_score"] + bonus

    ranked = sort_contexts(ranked, source="unified", sort_by=sort_by)

    log_stage("metadata_ranking_and_sorting", len(ranked))

    contexts = []
    references = []
    seen_parents = set()
    seen_references = set()

    for child in ranked:
        source = child["source"]

        if source == "docdb":
            identity = (
                source,
                str(child["docdb_id"]),
                str(child["parent_id"]),
            )
        else:
            identity = (
                source,
                str(child["indico_id"]),
                str(child["parent_id"]),
            )

        if identity in seen_parents:
            continue

        if persistent_metadata is not None:
            if retrieval_state is None:
                raise RuntimeError(
                    "Persistent parent reconstruction requires retrieval_state"
                )

            if source == "docdb":
                parent = reconstruct_persistent_docdb_parent(
                    docdb_collection,
                    persistent_metadata,
                    child,
                    active_versions=retrieval_state.active_versions,
                )
            else:
                parent = reconstruct_persistent_indico_parent(
                    indico_collection,
                    persistent_metadata,
                    child,
                    quarantined_attachments=quarantined_attachments,
                )
        elif source == "docdb":
            parent = reconstruct_active_parent(
                docdb_collection,
                manifest_collection,
                child,
            )
        else:
            parent = reconstruct_indico_parent(
                indico_collection,
                child,
            )

        seen_parents.add(identity)

        context = {
            "source": source,
            "parent_id": child["parent_id"],
            "parent": parent,
            "best_child_id": child["document_id"],
            "best_child_text": child["cleaned_text"],
            "reranker_score": child["reranker_score"],
            "metadata_score": child["metadata_score"],
            "combined_score": child["combined_score"],
            "retrieval_methods": child.get("retrieval_methods", []),
        }
        if hybrid_mode:
            context["hybrid_mode"] = True
            context["hybrid_person"] = hybrid_metadata["person"]
            context["verified_person_match"] = child.get(
                "verified_person_match", False
            )
            context["verified_person_record"] = child.get(
                "verified_person_record"
            )

        contexts.append(context)

        url = (
            parent.get("attachment_url")
            or parent.get("docdb_url")
            or parent.get("event_url")
        )

        url = normalize_reference_url(url)

        if hybrid_mode:
            if (
                not url
                or (
                    url not in seen_references
                    and len(references) >= max_references
                )
            ):
                contexts.pop()
                continue

            context["reference_url"] = url

        if url and url not in seen_references:
            seen_references.add(url)
            if len(references) < max_references:
                references.append({
                    "source": source,
                    "url": url,
                    "title": (
                        parent.get("presentation_title")
                        or parent.get("title")
                        or parent.get("document_title")
                        or ""
                    ),
                })

        if len(contexts) >= top_k:
            break

    log_stage("parent_reconstruction_and_references", len(contexts))
    logger.info(
        "RETRIEVAL_TOTAL elapsed=%.4fs contexts=%d references=%d",
        time.perf_counter() - retrieval_started,
        len(contexts),
        len(references),
    )

    return {
        "contexts": contexts,
        "references": references,
    }
