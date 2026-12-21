"""Disk-backed BM25 retrieval using compressed postings."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from src.retrieval.compact_bm25 import (
    tokenize,
    accumulate_scores,
)


class PersistentBM25:
    """Search a fixed, prebuilt BM25 index."""

    def __init__(self, index_path):
        self.path = Path(index_path).resolve()

        self.manifest = json.loads(
            (self.path / "manifest.json").read_text()
        )

        self.corpus_size = self.manifest["corpus_size"]
        self.avgdl = self.manifest["avgdl"]
        self.k1 = self.manifest["k1"]
        self.b = self.manifest["b"]

        self.document_lengths = np.load(
            self.path / "doc_lengths.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        if len(self.document_lengths) != self.corpus_size:
            raise ValueError("Document length count mismatch")

        if self.avgdl <= 0:
            raise ValueError("Invalid average document length")

        self.database = self.path / "postings.sqlite3"

        if not self.database.is_file():
            raise FileNotFoundError(self.database)

    def _connect(self):
        conn = sqlite3.connect(
            self.database.as_uri() + "?mode=ro",
            uri=True,
        )
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA cache_size = -16384")
        return conn

    def _score(self, query, conn):
        scores = np.zeros(
            self.corpus_size, dtype=np.float64
        )

        for term in tokenize(query):
            row = conn.execute(
                "SELECT idf, data FROM postings WHERE term = ?",
                (term,),
            ).fetchone()

            if row is None:
                continue

            idf, blob = row

            accumulate_scores(
                scores,
                blob,
                self.document_lengths,
                idf,
                self.avgdl,
                k1=self.k1,
                b=self.b,
            )

        return scores

    def get_scores(self, query):
        """Return all scores for numerical validation."""

        with closing(self._connect()) as conn:
            return self._score(query, conn)

    def search(self, query, candidate_count=30):
        """Return the highest-scoring positive matches."""

        if candidate_count <= 0 or not query.strip():
            return []

        with closing(self._connect()) as conn:
            scores = self._score(query, conn)

            positive = np.flatnonzero(scores > 0)

            if not len(positive):
                return []

            k = min(candidate_count, len(positive))

            if len(positive) > k:
                values = scores[positive]
                partition = np.argpartition(values, -k)
                threshold = values[partition[-k]]

                higher = positive[values > threshold]
                tied = positive[values == threshold]

                selected = np.concatenate(
                    (higher, tied[:k-len(higher)])
                )
            else:
                selected = positive

            ranked = sorted(
                selected,
                key=lambda i: (-scores[i], int(i)),
            )

            results = []

            for doc_id in ranked:
                row = conn.execute(
                    "SELECT child_id FROM documents "
                    "WHERE doc_id = ?",
                    (int(doc_id),),
                ).fetchone()

                if row is None:
                    raise ValueError(
                        f"Missing document mapping: {doc_id}"
                    )

                results.append({
                    "document_id": row[0],
                    "bm25_score": float(scores[doc_id]),
                    "retrieval_method": "keyword",
                })

            return results


    def iter_ranked_batches(self, query, batch_size=128):
        """Yield positive BM25 matches in deterministic ranked batches."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not query.strip():
            return

        with closing(self._connect()) as conn:

            scores = self._score(query, conn)

            positive = np.flatnonzero(scores > 0)

            if not len(positive):
                return

            # Stable sorting preserves document ID order for ties.
            ranked = positive[
                np.argsort(
                    -scores[positive],
                    kind="stable",
                )
            ]

            for start in range(0, len(ranked), batch_size):

                doc_ids = [
                    int(i)
                    for i in ranked[start:start + batch_size]
                ]

                placeholders = ",".join(
                    "?" for _ in doc_ids
                )

                mappings = dict(conn.execute(
                    "SELECT doc_id, child_id FROM documents "
                    f"WHERE doc_id IN ({placeholders})",
                    doc_ids,
                ))

                if len(mappings) != len(doc_ids):
                    raise RuntimeError(
                        "Missing persistent BM25 document mappings"
                    )

                yield [
                    {
                        "document_id": mappings[doc_id],
                        "bm25_score": float(scores[doc_id]),
                        "retrieval_method": "keyword",
                    }
                    for doc_id in doc_ids
                ]
