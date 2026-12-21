"""Lightweight, deterministic presentation metadata lookup."""

import calendar
import re
import sqlite3
import unicodedata

from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit


NICKNAME_GROUPS = (
    ("michael", "mike"),
    ("kenneth", "ken"),
    ("thomas", "tom"),
    ("robert", "rob", "bob"),
    ("william", "will", "bill"),
    ("james", "jim"),
    ("richard", "rick", "dick"),
    ("steven", "stephen", "steve"),
    ("daniel", "dan"),
    ("christopher", "chris"),
    ("david", "dave"),
    ("joseph", "joe"),
    ("benjamin", "ben"),
)

MONTHS = {
    name.casefold(): number
    for number, name in enumerate(calendar.month_name)
    if name
}

MONTHS.update({
    name.casefold(): number
    for number, name in enumerate(calendar.month_abbr)
    if name
})


def normalize(value):
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )
    value = value.casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def parse_speakers(value):
    """Parse Indico's surname, given-name speaker format."""

    raw = str(value or "").strip()

    if not raw:
        return []

    raw = re.sub(r"\([^)]*\)", "", raw)

    if normalize(raw) in {
        "unknown", "unknown author", "unknown speaker",
        "none", "n a", "tbd", "anonymous"
    }:
        return []

    names = []

    for group in re.split(r"[;\n]+", raw):
        parts = [
            part.strip()
            for part in group.split(",")
            if part.strip()
        ]

        if len(parts) >= 2 and len(parts) % 2 == 0:
            for i in range(0, len(parts), 2):
                names.append(
                    f"{parts[i + 1]} {parts[i]}"
                )
        elif len(parts) == 1:
            names.append(parts[0])

    return [
        name for name in names
        if len(normalize(name).split()) >= 2
        and normalize(name) not in {
            "unknown author", "unknown speaker",
            "author non collaborator"
        }
    ]


def name_aliases(name):
    """Generate full-name aliases, not surname-only aliases."""

    normalized = normalize(name)
    tokens = normalized.split()

    if len(tokens) < 2:
        return set()

    aliases = {normalized}

    aliases.add(
        " ".join([tokens[-1]] + tokens[:-1])
    )

    first = tokens[0]
    remainder = tokens[1:]

    for group in NICKNAME_GROUPS:
        if first in group:
            for variant in group:
                aliases.add(
                    " ".join([variant] + remainder)
                )
                aliases.add(
                    " ".join(
                        [tokens[-1], variant] + tokens[1:-1]
                    )
                )

    return aliases


def extract_dates(query):
    """Support one explicit year or month/year constraint."""

    query = query.casefold()

    years = re.findall(
        r"\b(?:19|20)\d{2}\b", query
    )

    if not years:
        return None, None

    if len(set(years)) != 1:
        return None, None

    year = int(years[0])

    for month_name, month in MONTHS.items():
        if re.search(
            rf"\b{re.escape(month_name)}\s+{year}\b",
            query
        ):
            last_day = calendar.monthrange(year, month)[1]

            return (
                date(year, month, 1).isoformat(),
                date(year, month, last_day).isoformat(),
            )

    return (
        date(year, 1, 1).isoformat(),
        date(year, 12, 31).isoformat(),
    )


def valid_url(value):
    value = str(value or "").strip()

    try:
        parsed = urlsplit(value)
    except ValueError:
        return ""

    if parsed.scheme not in {"http", "https"}:
        return ""

    if not parsed.netloc or any(c.isspace() for c in value):
        return ""

    return value


class MetadataLookup:

    def __init__(self, index_path, quarantined=()):
        self.index_path = Path(index_path).resolve()
        self.quarantined = frozenset(quarantined)

        self.registry = defaultdict(set)
        self.display_names = {}

        self._build_registry()

    def _connect(self):
        conn = sqlite3.connect(
            self.index_path.as_uri() + "?mode=ro",
            uri=True,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return conn

    def _build_registry(self):
        conn = self._connect()

        try:
            rows = conn.execute("""
                SELECT attachment_id, speaker_name
                FROM indico_attachments
                WHERE speaker_name IS NOT NULL
            """)

            for row in rows:
                if row["attachment_id"] in self.quarantined:
                    continue

                for name in parse_speakers(
                    row["speaker_name"]
                ):
                    canonical = normalize(name)

                    self.display_names.setdefault(
                        canonical, name
                    )

                    for alias in name_aliases(name):
                        self.registry[alias].add(canonical)

        finally:
            conn.close()

    def resolve_people(self, query):
        normalized = normalize(query)
        tokens = normalized.split()

        matches = set()

        # Match complete token sequences, longest first.
        i = 0

        while i < len(tokens):
            found = False

            for length in range(
                min(8, len(tokens) - i), 1, -1
            ):
                alias = " ".join(tokens[i:i + length])

                if alias in self.registry:
                    matches.update(self.registry[alias])
                    i += length
                    found = True
                    break

            if not found:
                i += 1

        return sorted(matches)

    def interpret(self, query):
        normalized = normalize(query)
        people = self.resolve_people(query)

        presentation_intent = bool(re.search(
            r"\b(talks?|presentations?|presented|"
            r"present|slides?|seminars?)\b",
            normalized,
        ))

        content_intent = bool(re.search(
            r"\b(about|regarding|conclude|concluded|"
            r"explain|findings|results|describe|"
            r"discuss|discussed|how|why|summarize|"
            r"summary|reported)\b",
            normalized,
        ))

        date_from, date_to = extract_dates(query)

        oldest = bool(re.search(
            r"\b(oldest|earliest)\b", normalized
        ))

        # Conservative first implementation:
        # Only clear person-specific presentation queries
        # enter the deterministic lookup route.
        mode = "rag"

        if len(people) == 1 and presentation_intent:
            mode = "hybrid" if content_intent else "metadata"

        return {
            "mode": mode,
            "person": (
                self.display_names[people[0]]
                if len(people) == 1 else None
            ),
            "canonical_person": (
                people[0] if len(people) == 1 else None
            ),
            "ambiguous": len(people) > 1,
            "date_from": date_from,
            "date_to": date_to,
            "sort_by": "oldest" if oldest else "newest",
        }

    def search_presentations(
        self,
        canonical_person,
        date_from=None,
        date_to=None,
        sort_by="newest",
        limit=3,
    ):
        if canonical_person not in self.display_names:
            return []

        conn = self._connect()
        matches = []

        try:
            rows = conn.execute("""
                SELECT attachment_id, indico_id,
                       speaker_name, presentation_title,
                       meeting_name, effective_date,
                       attachment_url
                FROM indico_attachments
            """)

            for row in rows:
                record = dict(row)

                if record["attachment_id"] in self.quarantined:
                    continue

                speakers = {
                    normalize(name)
                    for name in parse_speakers(
                        record["speaker_name"]
                    )
                }

                if canonical_person not in speakers:
                    continue

                title = str(
                    record["presentation_title"] or ""
                ).strip()

                if not title:
                    continue

                url = valid_url(record["attachment_url"])

                if not url:
                    continue

                effective_date = str(
                    record["effective_date"] or ""
                )[:10]

                try:
                    date.fromisoformat(effective_date)
                except ValueError:
                    continue

                if date_from and effective_date < date_from:
                    continue

                if date_to and effective_date > date_to:
                    continue

                record["effective_date"] = effective_date
                record["attachment_url"] = url
                record["presentation_title"] = title

                matches.append(record)

        finally:
            conn.close()

        matches.sort(
            key=lambda row: (
                row["effective_date"],
                row["attachment_url"],
            ),
            reverse=(sort_by != "oldest"),
        )

        unique = []
        seen_presentations = set()
        seen_urls = set()

        for record in matches:
            url = record["attachment_url"]

            key = (
                record["indico_id"],
                normalize(record["presentation_title"]),
                record["effective_date"],
            )

            if key in seen_presentations or url in seen_urls:
                continue

            seen_presentations.add(key)
            seen_urls.add(url)

            unique.append(record)

        return unique[:max(0, min(limit, 3))]

    def hybrid_candidates(self, query):
        """Return eligible Indico attachments for hybrid retrieval."""

        intent = self.interpret(query)

        if intent["mode"] != "hybrid":
            return None

        canonical = intent["canonical_person"]
        conn = self._connect()
        records = {}

        try:
            rows = conn.execute("""
                SELECT attachment_id, indico_id,
                       speaker_name, presentation_title,
                       meeting_name, effective_date,
                       attachment_url
                FROM indico_attachments
            """)

            for row in rows:
                record = dict(row)
                attachment_id = record["attachment_id"]

                if attachment_id in self.quarantined:
                    continue

                speakers = {
                    normalize(name)
                    for name in parse_speakers(
                        record["speaker_name"]
                    )
                }

                if canonical not in speakers:
                    continue

                url = valid_url(record["attachment_url"])

                if not url:
                    continue

                effective_date = str(
                    record["effective_date"] or ""
                )[:10]

                try:
                    date.fromisoformat(effective_date)
                except ValueError:
                    continue

                if (
                    intent["date_from"]
                    and effective_date < intent["date_from"]
                ):
                    continue

                if (
                    intent["date_to"]
                    and effective_date > intent["date_to"]
                ):
                    continue

                record["attachment_url"] = url
                record["effective_date"] = effective_date

                records[str(attachment_id)] = record

        finally:
            conn.close()

        return {
            "intent": intent,
            "attachments": records,
        }

    def hybrid_docdb_candidates(self, query):
        """Return active DocDB attachments matching an author."""
        intent = self.interpret(query)

        if intent["mode"] != "hybrid":
            return None

        canonical = intent["canonical_person"]

        conn = self._connect()
        records = {}

        try:
            rows = conn.execute("""
                SELECT
                    a.attachment_key,
                    a.docdb_id,
                    a.docdb_version,
                    a.author,
                    a.authors,
                    a.title,
                    a.document_title,
                    a.effective_date,
                    a.event_url
                FROM docdb_attachments a
                JOIN docdb_active_versions v
                  ON a.docdb_id = v.docdb_id
                 AND a.docdb_version = v.active_version
            """)

            for row in rows:
                record = dict(row)

                authors = {
                    normalize(name)
                    for field in ("author", "authors")
                    for name in str(
                        record.get(field) or ""
                    ).split(",")
                    if name.strip()
                }

                if canonical not in authors:
                    continue

                url = valid_url(record["event_url"])

                if not url:
                    continue

                effective_date = str(
                    record["effective_date"] or ""
                )[:10]

                try:
                    date.fromisoformat(effective_date)
                except ValueError:
                    effective_date = ""

                if intent["date_from"]:
                    if not effective_date:
                        continue
                    if effective_date < intent["date_from"]:
                        continue

                if intent["date_to"]:
                    if not effective_date:
                        continue
                    if effective_date > intent["date_to"]:
                        continue

                record["event_url"] = url
                record["effective_date"] = effective_date
                record["author_count"] = len(authors)
                record["person_role"] = "author"

                records[str(record["attachment_key"])] = record

        finally:
            conn.close()

        return {
            "intent": intent,
            "attachments": records,
        }

    def lookup(self, query):
        intent = self.interpret(query)

        if intent["mode"] != "metadata":
            return None

        records = self.search_presentations(
            canonical_person=intent["canonical_person"],
            date_from=intent["date_from"],
            date_to=intent["date_to"],
            sort_by=intent["sort_by"],
        )

        return {
            "intent": intent,
            "records": records,
            "references": [
                record["attachment_url"]
                for record in records
            ],
        }
