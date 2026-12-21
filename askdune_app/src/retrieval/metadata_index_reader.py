"""Bounded-memory reader for attachment metadata in Chroma SQLite."""

import sqlite3
from pathlib import Path

from src.retrieval.compact_bm25_reader import (
    get_metadata_segment,
    load_active_versions,
)


COMMON_FIELDS = (
    "parent_id",
    "child_index",
    "child_count",
)

DOCDB_FIELDS = COMMON_FIELDS + (
    "docdb_id",
    "docdb_version",
    "event_url",
    "filename",
    "author",
    "authors",
    "title",
    "document_title",
    "created_date",
    "content_last_modified_date",
    "date",
    "creation_date",
    "created_at",
    "document_date",
)

INDICO_FIELDS = COMMON_FIELDS + (
    "indico_id",
    "attachment_id",
    "attachment_url",
    "filename",
    "speaker_name",
    "conveners",
    "presentation_title",
    "meeting_name",
    "start_date",
    "index_status",
)


def iter_metadata_children(
    database_path,
    *,
    source,
    batch_size=5000,
    limit=None,
):
    """Yield eligible child IDs and selected metadata."""

    if source not in ("docdb", "indico"):
        raise ValueError(f"Unsupported source: {source}")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    database_path = Path(database_path).resolve()

    if not database_path.is_file():
        raise FileNotFoundError(database_path)

    collection_name = (
        "DUNE_DOCDB_CHILDREN"
        if source == "docdb"
        else "DUNE_INDICO_CHILDREN"
    )

    fields = (
        DOCDB_FIELDS
        if source == "docdb"
        else INDICO_FIELDS
    )

    conn = sqlite3.connect(
        database_path.as_uri() + "?mode=ro",
        uri=True,
    )

    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("BEGIN")

        segment_id = get_metadata_segment(
            conn, collection_name
        )

        active_versions = (
            load_active_versions(conn)
            if source == "docdb"
            else None
        )

        last_rowid = 0
        yielded = 0

        field_placeholders = ",".join(
            "?" for _ in fields
        )

        while True:
            rows = conn.execute("""
                SELECT e.id, e.embedding_id
                FROM embeddings e NOT INDEXED
                WHERE e.segment_id = ?
                  AND e.id > ?
                ORDER BY e.id
                LIMIT ?
            """, (
                segment_id,
                last_rowid,
                batch_size,
            )).fetchall()

            if not rows:
                break

            last_rowid = rows[-1][0]

            # Keep metadata queries below SQLite's
            # traditional bound-parameter limit.
            for offset in range(0, len(rows), 500):
                subset = rows[offset:offset + 500]

                row_ids = [row[0] for row in subset]

                placeholders = ",".join(
                    "?" for _ in row_ids
                )

                metadata_by_id = {
                    row_id: {} for row_id in row_ids
                }

                sql = f"""
                    SELECT id, key, string_value,
                           int_value, float_value,
                           bool_value
                    FROM embedding_metadata
                    WHERE id IN ({placeholders})
                      AND key IN ({field_placeholders})
                """

                for record in conn.execute(
                    sql, (*row_ids, *fields)
                ):
                    row_id, key, sv, iv, fv, bv = record

                    if sv is not None:
                        value = sv
                    elif iv is not None:
                        value = iv
                    elif fv is not None:
                        value = fv
                    elif bv is not None:
                        value = bool(bv)
                    else:
                        continue

                    metadata_by_id[row_id][key] = value

                for row_id, child_id in subset:
                    metadata = metadata_by_id[row_id]

                    if source == "docdb":
                        docid = str(
                            metadata.get("docdb_id", "")
                        )

                        version = int(
                            metadata["docdb_version"]
                        )

                        if active_versions.get(docid) != version:
                            continue

                    elif metadata.get(
                        "index_status"
                    ) != "complete":
                        continue

                    yield row_id, child_id, metadata

                    yielded += 1

                    if limit is not None and yielded >= limit:
                        return

    finally:
        conn.close()
