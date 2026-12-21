"""Build a persistent attachment-level metadata index."""

import argparse
import hashlib
import json
import os
import resource
import sqlite3
import time

from pathlib import Path

from src.retrieval.metadata_index_reader import (
    iter_metadata_children,
)

from src.retrieval.compact_bm25_reader import (
    load_active_versions,
)

from src.retrieval.metadata_filters import parse_date


SCHEMA = """
CREATE TABLE docdb_attachments (
    attachment_key TEXT PRIMARY KEY,
    docdb_id TEXT NOT NULL,
    docdb_version INTEGER NOT NULL,
    event_url TEXT NOT NULL,
    filename TEXT,
    author TEXT,
    authors TEXT,
    title TEXT,
    document_title TEXT,
    effective_date TEXT,
    UNIQUE(docdb_id, docdb_version, event_url)
);

CREATE TABLE docdb_parents (
    docdb_id TEXT NOT NULL,
    docdb_version INTEGER NOT NULL,
    parent_id TEXT NOT NULL,
    attachment_key TEXT NOT NULL,
    child_count INTEGER NOT NULL CHECK(child_count > 0),
    PRIMARY KEY(docdb_id, docdb_version, parent_id),
    FOREIGN KEY(attachment_key)
        REFERENCES docdb_attachments(attachment_key)
);

CREATE TABLE docdb_active_versions (
    docdb_id TEXT PRIMARY KEY,
    active_version INTEGER NOT NULL
);

CREATE TABLE indico_attachments (
    attachment_id TEXT PRIMARY KEY,
    indico_id TEXT NOT NULL,
    attachment_url TEXT NOT NULL,
    filename TEXT,
    speaker_name TEXT,
    conveners TEXT,
    presentation_title TEXT,
    meeting_name TEXT,
    effective_date TEXT
);

CREATE TABLE indico_parents (
    parent_id TEXT PRIMARY KEY,
    attachment_id TEXT NOT NULL,
    child_count INTEGER NOT NULL CHECK(child_count > 0),
    FOREIGN KEY(attachment_id)
        REFERENCES indico_attachments(attachment_id)
);

CREATE TABLE build_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Temporary validation records, removed before publication.
CREATE TABLE child_validation (
    source TEXT NOT NULL,
    parent_key TEXT NOT NULL,
    child_index INTEGER NOT NULL,
    child_count INTEGER NOT NULL,
    PRIMARY KEY(source, parent_key, child_index)
) WITHOUT ROWID;

CREATE INDEX docdb_attachment_date
    ON docdb_attachments(effective_date);

CREATE INDEX docdb_attachment_document
    ON docdb_attachments(docdb_id, docdb_version);

CREATE INDEX docdb_parent_attachment
    ON docdb_parents(attachment_key);

CREATE INDEX indico_attachment_date
    ON indico_attachments(effective_date);

CREATE INDEX indico_attachment_event
    ON indico_attachments(indico_id);

CREATE INDEX indico_parent_attachment
    ON indico_parents(attachment_id);
"""


def effective_date(metadata, source):
    fields = (
        ("start_date",)
        if source == "indico"
        else (
            "created_date",
            "content_last_modified_date",
            "date",
            "creation_date",
            "created_at",
            "document_date",
        )
    )

    for field in fields:
        parsed = parse_date(metadata.get(field))

        if parsed is not None:
            return parsed.isoformat()

    return None


def required_text(metadata, field):
    value = metadata.get(field)

    if value is None or not str(value).strip():
        raise ValueError(f"Missing required field: {field}")

    return str(value)


def source_signature(path):
    stat = path.stat()

    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
    }


def insert_consistent(conn, table, columns, values, key_count):
    """Insert a record or validate it against the existing record."""

    placeholders = ",".join("?" for _ in columns)
    names = ",".join(columns)

    cursor = conn.execute(
        f"INSERT OR IGNORE INTO {table} "
        f"({names}) VALUES ({placeholders})",
        values,
    )

    if cursor.rowcount == 1:
        return

    where = " AND ".join(
        f"{column} = ?"
        for column in columns[:key_count]
    )

    existing = conn.execute(
        f"SELECT {names} FROM {table} WHERE {where}",
        values[:key_count],
    ).fetchone()

    if existing != tuple(values):
        raise ValueError(
            f"Inconsistent metadata in {table}: "
            f"{values[:key_count]}"
        )


def add_child(conn, source, child_id, md):
    parent_id = required_text(md, "parent_id")

    index = md.get("child_index")
    count = md.get("child_count")

    if (
        type(index) is not int
        or type(count) is not int
        or count <= 0
        or not 0 <= index < count
    ):
        raise ValueError(
            f"Invalid child index/count: {child_id}"
        )

    if source == "docdb":
        docid = required_text(md, "docdb_id")
        version = int(md["docdb_version"])
        url = required_text(md, "event_url")

        expected_id = (
            f"docdb_child_{docid}_v{version}_"
            f"{parent_id}_{index + 1}"
        )

        if child_id != expected_id:
            raise ValueError(
                f"Unexpected DocDB child ID: {child_id}"
            )

        if not parent_id.startswith(docid + "_"):
            raise ValueError(
                f"Invalid DocDB parent ID: {parent_id}"
            )

        identity = json.dumps(
            [docid, version, url],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        attachment_key = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        insert_consistent(
            conn,
            "docdb_attachments",
            (
                "attachment_key",
                "docdb_id",
                "docdb_version",
                "event_url",
                "filename",
                "author",
                "authors",
                "title",
                "document_title",
                "effective_date",
            ),
            (
                attachment_key,
                docid,
                version,
                url,
                md.get("filename"),
                md.get("author"),
                md.get("authors"),
                md.get("title"),
                md.get("document_title"),
                effective_date(md, source),
            ),
            1,
        )

        insert_consistent(
            conn,
            "docdb_parents",
            (
                "docdb_id",
                "docdb_version",
                "parent_id",
                "attachment_key",
                "child_count",
            ),
            (
                docid,
                version,
                parent_id,
                attachment_key,
                count,
            ),
            3,
        )

        parent_key = json.dumps(
            [docid, version, parent_id],
            separators=(",", ":"),
        )

    elif source == "indico":
        event_id = required_text(md, "indico_id")
        attachment_id = required_text(md, "attachment_id")
        url = required_text(md, "attachment_url")

        attachment_hash = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()[:16]

        expected_attachment = (
            f"{event_id}_{attachment_hash}"
        )

        if attachment_id != expected_attachment:
            raise ValueError(
                f"Unexpected Indico attachment ID: "
                f"{attachment_id}"
            )

        if not parent_id.startswith(
            f"indico_{attachment_id}_"
        ):
            raise ValueError(
                f"Invalid Indico parent ID: {parent_id}"
            )

        expected_id = (
            f"indico_child_{parent_id}_{index + 1}"
        )

        if child_id != expected_id:
            raise ValueError(
                f"Unexpected Indico child ID: {child_id}"
            )

        insert_consistent(
            conn,
            "indico_attachments",
            (
                "attachment_id",
                "indico_id",
                "attachment_url",
                "filename",
                "speaker_name",
                "conveners",
                "presentation_title",
                "meeting_name",
                "effective_date",
            ),
            (
                attachment_id,
                event_id,
                url,
                md.get("filename"),
                md.get("speaker_name"),
                md.get("conveners"),
                md.get("presentation_title"),
                md.get("meeting_name"),
                effective_date(md, source),
            ),
            1,
        )

        insert_consistent(
            conn,
            "indico_parents",
            (
                "parent_id",
                "attachment_id",
                "child_count",
            ),
            (
                parent_id,
                attachment_id,
                count,
            ),
            1,
        )

        parent_key = parent_id

    else:
        raise ValueError(source)

    conn.execute("""
        INSERT INTO child_validation
        VALUES (?, ?, ?, ?)
    """, (source, parent_key, index, count))


def validate_children(conn, source, pilot):
    incomplete = conn.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT parent_key
            FROM child_validation
            WHERE source = ?
            GROUP BY parent_key
            HAVING COUNT(*) != MAX(child_count)
                OR MIN(child_count) != MAX(child_count)
                OR MIN(child_index) != 0
                OR MAX(child_index) != MAX(child_count) - 1
        )
    """, (source,)).fetchone()[0]

    print(
        f"{source}: incomplete parents = {incomplete:,}",
        flush=True,
    )

    if incomplete and not pilot:
        raise ValueError(
            f"{source}: incomplete parent records"
        )

    return incomplete


def load_indico_quarantine(base, database_path):
    path = base / "metadata_index/indico_quarantine.json"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Indico quarantine list: {path}"
        )

    with path.open() as f:
        data = json.load(f)

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported quarantine schema")

    if Path(data["source"]).resolve() != database_path.resolve():
        raise ValueError("Quarantine source path mismatch")

    signature = source_signature(database_path)

    expected = {
        key: signature[key]
        for key in ("size", "mtime_ns", "inode")
    }

    if data["source_signature"] != expected:
        raise RuntimeError(
            "Indico quarantine list is stale. "
            "Repeat the integrity audit before building."
        )

    attachments = data["attachments"]

    if len(attachments) != data["attachment_count"]:
        raise ValueError("Quarantine attachment count mismatch")

    if any(
        key != value["attachment_id"]
        for key, value in attachments.items()
    ):
        raise ValueError("Invalid quarantine attachment IDs")

    return data


def build_index(base, output, limit=None):
    base = Path(base).resolve()
    output = Path(output).resolve()

    partial = output.with_name(output.name + ".partial")

    if output.exists() or partial.exists():
        raise FileExistsError(
            f"Output or partial database already exists: "
            f"{output}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)

    paths = {
        source: (
            base / f"{source}_merged_2026"
            / "chroma.sqlite3"
        )
        for source in ("docdb", "indico")
    }

    signatures = {
        source: source_signature(path)
        for source, path in paths.items()
    }

    quarantine = load_indico_quarantine(
        base, paths["indico"]
    )

    quarantined_attachments = set(
        quarantine["attachments"]
    )

    print(
        f"Quarantined Indico attachments: "
        f"{len(quarantined_attachments):,}",
        flush=True,
    )

    start = time.perf_counter()

    conn = sqlite3.connect(partial)

    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("PRAGMA temp_store=FILE")
        conn.executescript(SCHEMA)

        manifest_conn = sqlite3.connect(
            paths["docdb"].as_uri() + "?mode=ro",
            uri=True,
        )

        try:
            manifest_conn.execute("PRAGMA query_only=ON")
            manifest_conn.execute("PRAGMA cache_size=-32768")

            versions = load_active_versions(manifest_conn)
        finally:
            manifest_conn.close()

        conn.executemany(
            "INSERT INTO docdb_active_versions VALUES (?, ?)",
            versions.items(),
        )

        conn.commit()

        print(
            f"Active DocDB versions: {len(versions):,}",
            flush=True,
        )

        for source, path in paths.items():
            source_start = time.perf_counter()
            count = 0
            skipped = 0

            print(f"\n===== {source.upper()} =====", flush=True)

            for rowid, child_id, md in iter_metadata_children(
                path,
                source=source,
                batch_size=5000,
                limit=limit,
            ):
                if source == "docdb":
                    docid = str(md["docdb_id"])
                    version = int(md["docdb_version"])

                    if versions.get(docid) != version:
                        raise ValueError(
                            "Active version manifest mismatch"
                        )

                if (
                    source == "indico"
                    and md["attachment_id"]
                    in quarantined_attachments
                ):
                    skipped += 1
                    continue

                add_child(conn, source, child_id, md)
                count += 1

                if count % 10000 == 0:
                    conn.commit()

                if count % 100000 == 0:
                    elapsed = (
                        time.perf_counter() - source_start
                    )

                    print(
                        f"{count:,} children | "
                        f"{elapsed:.1f}s | "
                        f"{count/elapsed:,.1f} children/s",
                        flush=True,
                    )

            conn.commit()

            print(
                f"Quarantined children skipped: {skipped:,}",
                flush=True,
            )

            if source == "indico" and limit is None:
                expected = quarantine["quarantined_child_count"]

                if skipped != expected:
                    raise ValueError(
                        f"Quarantine count mismatch: "
                        f"expected {expected}, got {skipped}"
                    )

            conn.execute(
                "INSERT INTO build_info VALUES (?, ?)",
                (f"{source}_quarantined_children", str(skipped)),
            )

            if count == 0:
                raise ValueError(
                    f"No eligible {source} children"
                )

            incomplete = validate_children(
                conn, source, pilot=limit is not None
            )

            for suffix in ("attachments", "parents"):
                table = f"{source}_{suffix}"

                total = conn.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]

                print(f"{table}: {total:,}", flush=True)

            print(f"Children: {count:,}", flush=True)

            print(
                f"Elapsed: "
                f"{time.perf_counter()-source_start:.2f}s",
                flush=True,
            )

            conn.executemany(
                "INSERT INTO build_info VALUES (?, ?)",
                [
                    (f"{source}_children", str(count)),
                    (
                        f"{source}_incomplete_parents",
                        str(incomplete),
                    ),
                ],
            )

            conn.commit()

        for source, path in paths.items():
            if source_signature(path) != signatures[source]:
                raise RuntimeError(
                    f"Source changed during build: {source}"
                )

        conn.executemany(
            "INSERT INTO build_info VALUES (?, ?)",
            [
                ("schema_version", "1"),
                (
                    "indico_quarantine",
                    json.dumps(quarantine),
                ),
                ("pilot", json.dumps(limit is not None)),
                ("limit_per_source", json.dumps(limit)),
                ("source_signatures", json.dumps(signatures)),
                ("build_timestamp", str(time.time())),
            ],
        )

        conn.execute("DROP TABLE child_validation")
        conn.commit()

        foreign_errors = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if foreign_errors:
            raise RuntimeError("Foreign key validation failed")

        conn.execute("VACUUM")

        result = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if result != "ok":
            raise RuntimeError(result)

    finally:
        conn.close()

    if output.exists():
        raise FileExistsError(output)

    os.rename(partial, output)

    print("\n===== BUILD COMPLETED =====")
    print(f"Database: {output}")
    print(f"Size: {output.stat().st_size/1024**2:.2f} MiB")
    print(f"Elapsed: {time.perf_counter()-start:.2f}s")

    print(
        f"Peak RSS: "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MiB"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    build_index(
        args.base,
        args.output,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
