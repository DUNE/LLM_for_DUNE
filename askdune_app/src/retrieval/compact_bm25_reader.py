"""Read-only sequential extraction from a fixed ChromaDB snapshot."""

import sqlite3


def get_metadata_segment(conn, collection_name):
    rows = conn.execute("""
        SELECT s.id
        FROM segments s
        JOIN collections c ON c.id = s.collection
        WHERE c.name = ? AND s.scope = 'METADATA'
    """, (collection_name,)).fetchall()

    if len(rows) != 1:
        raise ValueError(
            f"Expected one metadata segment for {collection_name}"
        )

    return rows[0][0]


def load_active_versions(conn):
    segment = get_metadata_segment(
        conn, "DUNE_DOCDB_VERSION_MANIFEST"
    )

    versions = {}

    rows = conn.execute("""
        SELECT e.embedding_id, d.string_value, v.int_value
        FROM embeddings e
        LEFT JOIN embedding_metadata d
            ON d.id = e.id AND d.key = 'docdb_id'
        LEFT JOIN embedding_metadata v
            ON v.id = e.id AND v.key = 'active_version'
        WHERE e.segment_id = ?
    """, (segment,))

    for record_id, docdb_id, version in rows:
        if record_id.startswith("docdb_staged_"):
            continue

        if (
            not docdb_id
            or record_id != f"docdb_active_version_{docdb_id}"
            or version is None
            or version < 1
            or docdb_id in versions
        ):
            raise ValueError(f"Invalid manifest record: {record_id}")

        versions[docdb_id] = version

    return versions


def iter_active_docdb_children(
    database_path, batch_size=10000, start_rowid=0
):
    """Yield active, nonblank children in internal row-ID order."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    conn = sqlite3.connect(
        f"file:{database_path}?mode=ro", uri=True
    )

    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA cache_size = -65536")
        conn.execute("BEGIN")

        segment = get_metadata_segment(
            conn, "DUNE_DOCDB_CHILDREN"
        )
        active_versions = load_active_versions(conn)

        last_id = start_rowid

        query = """
            SELECT e.id, e.embedding_id, t.c0,
                   d.string_value, v.string_value
            FROM embeddings e NOT INDEXED
            LEFT JOIN embedding_fulltext_search_content t
                ON t.id = e.id
            LEFT JOIN embedding_metadata d
                ON d.id = e.id AND d.key = 'docdb_id'
            LEFT JOIN embedding_metadata v
                ON v.id = e.id AND v.key = 'docdb_version'
            WHERE e.segment_id = ?
            AND e.id > ?
            ORDER BY e.id
            LIMIT ?
        """

        while active_versions:
            rows = conn.execute(
                query, (segment, last_id, batch_size)
            ).fetchall()

            if not rows:
                break

            last_id = rows[-1][0]

            for rowid, child_id, text, docdb_id, version in rows:
                if docdb_id is None or version is None:
                    raise ValueError(
                        f"Missing version metadata: {child_id}"
                    )

                if active_versions.get(docdb_id) != int(version):
                    continue

                if not text or not text.strip():
                    continue

                yield rowid, child_id, text

    finally:
        conn.close()


def iter_complete_indico_children(
    database_path, batch_size=5000, start_rowid=0
):
    """Yield completed Indico children in internal row-ID order."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    conn = sqlite3.connect(
        f"file:{database_path}?mode=ro", uri=True
    )

    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA cache_size = -65536")
        conn.execute("BEGIN")

        segment = get_metadata_segment(
            conn, "DUNE_INDICO_CHILDREN"
        )

        last_id = start_rowid

        query = """
            SELECT e.id, e.embedding_id, t.c0
            FROM embeddings e NOT INDEXED
            JOIN embedding_metadata s
                ON s.id = e.id
                AND s.key = 'index_status'
                AND s.string_value = 'complete'
            LEFT JOIN embedding_fulltext_search_content t
                ON t.id = e.id
            WHERE e.segment_id = ?
            AND e.id > ?
            ORDER BY e.id
            LIMIT ?
        """

        while True:
            rows = conn.execute(
                query, (segment, last_id, batch_size)
            ).fetchall()

            if not rows:
                break

            last_id = rows[-1][0]

            for rowid, child_id, text in rows:
                if text is None:
                    raise ValueError(
                        f"Missing Indico child text: {child_id}"
                    )

                yield rowid, child_id, text

    finally:
        conn.close()
