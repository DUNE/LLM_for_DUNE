"""Disk-backed attachment-level metadata retrieval."""

import json
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.retrieval.metadata_filters import matches_metadata


class PersistentMetadata:
    """Search attachment metadata without scanning Chroma children."""

    SCHEMA_VERSION = 1

    def __init__(self, index_path: str | Path):
        self.index_path = Path(index_path).resolve()

        if not self.index_path.is_file():
            raise FileNotFoundError(self.index_path)

        with self._connect() as conn:
            self.build_info = dict(
                conn.execute(
                    "SELECT key, value FROM build_info"
                ).fetchall()
            )

        version = int(
            self.build_info.get("schema_version", -1)
        )

        if version != self.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported metadata schema: {version}"
            )

        if json.loads(
            self.build_info.get("pilot", "true")
        ):
            raise ValueError(
                "Pilot metadata indexes cannot be used for retrieval"
            )

        for source in ("docdb", "indico"):
            incomplete = int(
                self.build_info[
                    f"{source}_incomplete_parents"
                ]
            )

            if incomplete != 0:
                raise ValueError(
                    f"{source}: {incomplete} incomplete parents"
                )

    @contextmanager
    def _connect(self):
        """Open an independent read-only SQLite connection."""

        conn = sqlite3.connect(
            self.index_path.as_uri() + "?mode=ro",
            uri=True,
        )

        try:
            conn.row_factory = sqlite3.Row

            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA cache_size=-16384")

            yield conn

        finally:
            conn.close()

    @staticmethod
    def _validate_source(source: str):
        if source not in ("docdb", "indico"):
            raise ValueError(
                f"Unsupported source: {source}"
            )

    @staticmethod
    def _prepare_metadata(
        row: sqlite3.Row,
        source: str,
    ) -> dict[str, Any]:
        """Restore fields expected by existing metadata filters."""

        metadata = dict(row)
        metadata["source"] = source

        if source == "docdb":
            metadata["created_date"] = metadata.get(
                "effective_date"
            )

        else:
            metadata["start_date"] = metadata.get(
                "effective_date"
            )

            metadata["index_status"] = "complete"

        return metadata

    def search_attachments(
        self,
        *,
        source: str,
        person: str | None = None,
        title: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return all attachments satisfying explicit filters."""

        self._validate_source(source)

        if not any(
            value is not None
            for value in (
                person,
                title,
                date_from,
                date_to,
            )
        ):
            return []

        matches = []

        if source == "docdb":
            sql = """
                SELECT a.*
                FROM docdb_attachments AS a
                JOIN docdb_active_versions AS v
                  ON a.docdb_id = v.docdb_id
                 AND a.docdb_version = v.active_version
            """

        else:
            sql = """
                SELECT *
                FROM indico_attachments
            """

        with self._connect() as conn:
            for row in conn.execute(sql):
                metadata = self._prepare_metadata(
                    row,
                    source,
                )

                if matches_metadata(
                    metadata,
                    source=source,
                    person=person,
                    title=title,
                    date_from=date_from,
                    date_to=date_to,
                ):
                    matches.append(metadata)

        return matches

    def get_attachment_parents(
        self,
        *,
        source: str,
        attachment_id: str,
    ) -> list[dict[str, Any]]:
        """Return parent mappings for one attachment."""

        self._validate_source(source)

        if source == "docdb":
            sql = """
                SELECT p.*
                FROM docdb_parents AS p
                JOIN docdb_active_versions AS v
                  ON p.docdb_id = v.docdb_id
                 AND p.docdb_version = v.active_version
                WHERE p.attachment_key = ?
                ORDER BY p.parent_id
            """

        else:
            sql = """
                SELECT *
                FROM indico_parents
                WHERE attachment_id = ?
                ORDER BY parent_id
            """

        with self._connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    sql,
                    (attachment_id,),
                )
            ]

    def get_active_versions(self) -> dict[str, int]:
        """Return the DocDB manifest stored in this snapshot."""

        with self._connect() as conn:
            return {
                str(row["docdb_id"]): int(
                    row["active_version"]
                )
                for row in conn.execute("""
                    SELECT docdb_id, active_version
                    FROM docdb_active_versions
                """)
            }

    def get_docdb_parent(
        self,
        *,
        docdb_id: str,
        docdb_version: int,
        parent_id: str,
    ) -> dict[str, Any] | None:
        """Return one parent belonging to the active DocDB version."""

        sql = """
            SELECT p.*, a.event_url
            FROM docdb_parents AS p
            JOIN docdb_active_versions AS v
              ON p.docdb_id = v.docdb_id
             AND p.docdb_version = v.active_version
            JOIN docdb_attachments AS a
              ON p.attachment_key = a.attachment_key
            WHERE p.docdb_id = ?
              AND p.docdb_version = ?
              AND p.parent_id = ?
        """

        with self._connect() as conn:
            row = conn.execute(
                sql,
                (
                    str(docdb_id),
                    int(docdb_version),
                    str(parent_id),
                ),
            ).fetchone()

        return dict(row) if row is not None else None

    def get_indico_parent(
        self,
        *,
        parent_id: str,
        indico_id: str,
    ) -> dict[str, Any] | None:
        """Return one eligible parent belonging to an Indico event."""

        sql = """
            SELECT p.*, a.indico_id
            FROM indico_parents AS p
            JOIN indico_attachments AS a
              ON p.attachment_id = a.attachment_id
            WHERE p.parent_id = ?
              AND a.indico_id = ?
        """

        with self._connect() as conn:
            row = conn.execute(
                sql,
                (
                    str(parent_id),
                    str(indico_id),
                ),
            ).fetchone()

        return dict(row) if row is not None else None
