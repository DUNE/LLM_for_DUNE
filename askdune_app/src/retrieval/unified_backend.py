"""Unified DocDB + Indico retrieval backend for AskDUNE."""

import json
import logging
import os

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder

from config import EMBEDDING_MODEL, RERANKER_MODEL
from src.embedder.embedding_wrappers import OriginalEmbedder
from src.retrieval.parent_child_adapter import format_parent_child_results
from src.retrieval.unified_retriever import search_unified_parent_contexts
from src.retrieval.persistent_metadata import PersistentMetadata
from src.retrieval.persistent_bm25 import PersistentBM25
from src.retrieval.retrieval_state import RetrievalState
from src.retrieval.indico_keyword_search import IndicoBM25Cache


logger = logging.getLogger(__name__)


def required_path(name: str, *, directory: bool = False) -> Path:
    value = os.environ.get(name, "").strip()

    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")

    path = Path(value).expanduser().resolve()

    exists = path.is_dir() if directory else path.is_file()

    if not exists:
        raise FileNotFoundError(f"{name}: {path}")

    return path


class UnifiedRetrievalBackend:
    """Search versioned DocDB and Indico parent-child collections."""

    def __init__(self, index_path: str):

        self.full_scale = (
            os.environ.get("ASKDUNE_FULL_SCALE", "false")
            .strip().lower() in ("true", "1", "yes")
        )

        self.retrieval_state = None
        self.persistent_metadata = None
        self.persistent_bm25 = None
        self.indico_bm25_cache = None
        self.persistent_indico_bm25 = None
        self.quarantined_attachments = frozenset()
        self.metadata_candidate_count = 10

        if self.full_scale:
            self._initialize_full_scale()
        else:
            self._initialize_legacy(index_path)

        logger.info("Initializing embedding model: %s", EMBEDDING_MODEL)

        self.embedder = OriginalEmbedder(
            model_name=EMBEDDING_MODEL,
            device="cpu",
        )

        logger.info("Initializing reranker: %s", RERANKER_MODEL)

        self.reranker = CrossEncoder(
            RERANKER_MODEL,
            device="cpu",
        )

        logger.info("Unified retrieval backend initialized")

    def _initialize_legacy(self, index_path: str):

        path = Path(index_path).resolve()

        if not path.is_dir():
            raise FileNotFoundError(
                f"Unified index not found: {path}"
            )

        self.client = chromadb.PersistentClient(path=str(path))

        self.docdb = self.client.get_collection(
            "DUNE_DOCDB_CHILDREN"
        )

        self.manifest = self.client.get_collection(
            "DUNE_DOCDB_VERSION_MANIFEST"
        )

        self.indico = self.client.get_collection(
            "DUNE_INDICO_CHILDREN"
        )

    def _initialize_full_scale(self):

        logger.info("Initializing full-scale AskDUNE retrieval")

        docdb_path = required_path(
            "DOCDB_INDEX_PATH", directory=True
        )

        indico_path = required_path(
            "INDICO_INDEX_PATH", directory=True
        )

        bm25_path = required_path(
            "DOCDB_BM25_INDEX_PATH", directory=True
        )

        indico_bm25_path = required_path(
            "INDICO_BM25_INDEX_PATH", directory=True
        )

        metadata_path = required_path(
            "METADATA_INDEX_PATH"
        )

        quarantine_path = required_path(
            "INDICO_QUARANTINE_PATH"
        )

        self.metadata_candidate_count = int(
            os.environ.get("METADATA_CANDIDATE_COUNT", "10")
        )

        if self.metadata_candidate_count <= 0:
            raise ValueError(
                "METADATA_CANDIDATE_COUNT must be positive"
            )

        logger.info("Loading persistent metadata")

        self.persistent_metadata = PersistentMetadata(
            metadata_path
        )

        info = self.persistent_metadata.build_info

        docdb_children = int(info["docdb_children"])
        indico_children = int(info["indico_children"])

        if docdb_children <= 0 or indico_children <= 0:
            raise RuntimeError("Invalid metadata child counts")

        self.retrieval_state = RetrievalState.from_metadata(
            self.persistent_metadata,
            docdb_active_child_count=docdb_children,
            indico_eligible_child_count=indico_children,
        )

        logger.info("Loading persistent DocDB BM25")

        self.persistent_bm25 = PersistentBM25(bm25_path)

        if self.persistent_bm25.manifest.get("pilot", True):
            raise RuntimeError(
                "Pilot BM25 indexes cannot be used for full-scale retrieval"
            )

        if self.persistent_bm25.corpus_size != docdb_children:
            raise RuntimeError(
                "DocDB BM25 and metadata child counts differ"
            )

        logger.info("Loading Indico quarantine")

        quarantine = json.loads(
            quarantine_path.read_text()
        )

        if quarantine.get("schema_version") != 1:
            raise RuntimeError("Unsupported quarantine schema")

        self.quarantined_attachments = frozenset(
            quarantine["attachments"]
        )

        if len(self.quarantined_attachments) != int(
            quarantine["attachment_count"]
        ):
            raise RuntimeError(
                "Indico quarantine attachment count mismatch"
            )

        if int(quarantine["quarantined_child_count"]) != int(
            info["indico_quarantined_children"]
        ):
            raise RuntimeError(
                "Indico quarantine and metadata counts differ"
            )

        logger.info("Loading persistent Indico BM25")

        self.persistent_indico_bm25 = PersistentBM25(
            indico_bm25_path
        )

        indico_manifest = self.persistent_indico_bm25.manifest

        if indico_manifest.get("source") != "indico":
            raise RuntimeError(
                "Invalid source for persistent Indico BM25"
            )

        if indico_manifest.get("pilot", True):
            raise RuntimeError(
                "Pilot Indico BM25 cannot be used in full-scale mode"
            )

        expected_indico_children = (
            indico_children
            + int(quarantine["quarantined_child_count"])
        )

        if (
            self.persistent_indico_bm25.corpus_size
            != expected_indico_children
        ):
            raise RuntimeError(
                "Indico BM25 corpus and metadata counts differ"
            )

        expected_database = (
            indico_path / "chroma.sqlite3"
        ).resolve()

        actual_database = Path(
            indico_manifest["database"]
        ).resolve()

        if actual_database != expected_database:
            raise RuntimeError(
                "Indico BM25 source database path mismatch"
            )

        logger.info(
            "Persistent Indico BM25 loaded: %d children",
            self.persistent_indico_bm25.corpus_size,
        )

        logger.info("Opening DocDB Chroma client")

        self.docdb_client = chromadb.PersistentClient(
            path=str(docdb_path)
        )

        self.docdb = self.docdb_client.get_collection(
            "DUNE_DOCDB_CHILDREN"
        )

        self.manifest = self.docdb_client.get_collection(
            "DUNE_DOCDB_VERSION_MANIFEST"
        )

        logger.info("Opening Indico Chroma client")

        self.indico_client = chromadb.PersistentClient(
            path=str(indico_path)
        )

        self.indico = self.indico_client.get_collection(
            "DUNE_INDICO_CHILDREN"
        )

        logger.info(
            "Full-scale snapshot: %d active DocDB children, "
            "%d eligible Indico children, %d active DocDB versions, "
            "%d quarantined Indico attachments",
            docdb_children,
            indico_children,
            len(self.retrieval_state.active_versions),
            len(self.quarantined_attachments),
        )

    def search(
        self,
        question: str,
        *,
        top_k: int = 5,
        k_embeddings: int = 30,
        diagnostics: dict[str, Any] | None = None,
        **filters: Any,
    ) -> tuple[list[str], list[str]]:

        """Return contexts and reference URLs for the LLM pipeline."""

        result = search_unified_parent_contexts(
            self.docdb,
            self.manifest,
            self.indico,
            self.embedder,
            question,
            self.reranker,
            candidate_count=k_embeddings,
            top_k=top_k,
            persistent_metadata=self.persistent_metadata,
            persistent_bm25=self.persistent_bm25,
            retrieval_state=self.retrieval_state,
            metadata_candidate_count=self.metadata_candidate_count,
            indico_bm25_cache=self.indico_bm25_cache,
            persistent_indico_bm25=self.persistent_indico_bm25,
            quarantined_attachments=self.quarantined_attachments,
            **filters,
        )

        snippets, references = format_parent_child_results(result)

        if diagnostics is not None:
            diagnostics.update({
                "candidate_count": k_embeddings,
                "top_k": top_k,
                "parents": [],
                "references": references,
            })

            for rank, item in enumerate(
                result.get("contexts", []), start=1
            ):
                parent = item["parent"]

                diagnostics["parents"].append({
                    "rank": rank,
                    "source": item["source"],
                    "parent_id": item["parent_id"],
                    "best_child_id": item["best_child_id"],
                    "best_child_text": item["best_child_text"],
                    "reranker_score": float(item["reranker_score"]),
                    "metadata_score": float(item["metadata_score"]),
                    "combined_score": float(item["combined_score"]),
                    "retrieval_methods": item.get(
                        "retrieval_methods", []
                    ),
                    "docdb_id": parent.get("docdb_id"),
                    "docdb_version": parent.get("docdb_version"),
                    "indico_id": parent.get("indico_id"),
                    "filename": parent.get("filename"),
                    "title": (
                        parent.get("presentation_title")
                        or parent.get("title")
                        or parent.get("document_title")
                    ),
                    "url": (
                        parent.get("attachment_url")
                        or parent.get("docdb_url")
                        or parent.get("event_url")
                    ),
                    "context_text": snippets[rank - 1],
                })

        return snippets, references
