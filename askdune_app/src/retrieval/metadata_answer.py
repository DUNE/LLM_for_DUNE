"""Deterministic answers for metadata-only queries."""

import html
import json
import re

from src.retrieval.metadata_lookup import parse_speakers


def safe_text(value):
    """Escape stored metadata before Markdown rendering."""
    value = " ".join(str(value or "").split())
    value = html.escape(value, quote=False)
    value = re.sub(r"([\\`*_\[\]#|])", r"\\\1", value)
    return value.replace("SOURCES:", "Sources:")


def format_metadata_answer(result):
    intent = result["intent"]
    records = result["records"][:3]

    person = safe_text(intent["person"])

    if not records:
        return (
            f"No matching indexed Indico presentations "
            f"were found for **{person}** "
            f"under the requested criteria.\n\n"
            "This does not necessarily mean that the person "
            "has not given such presentations."
        )

    order = (
        "earliest"
        if intent["sort_by"] == "oldest"
        else "most recent"
    )

    lines = [
        f"Here are the {len(records)} {order} matching "
        f"indexed Indico presentations listing "
        f"**{person}** as a speaker.",
        "",
    ]

    if intent.get("date_from") or intent.get("date_to"):
        lines.extend([
            "Requested date range: "
            f"{intent.get('date_from') or 'Any'} to "
            f"{intent.get('date_to') or 'Any'}.",
            "",
        ])

    for number, record in enumerate(records, 1):
        title = safe_text(record["presentation_title"])

        speakers = ", ".join(
            parse_speakers(record["speaker_name"])
        )

        meeting = safe_text(
            record.get("meeting_name") or "Not available"
        )

        lines.extend([
            f"{number}. **{title}**",
            f"   - **Speakers:** {safe_text(speakers)}",
            f"   - **Indexed date:** "
            f"{safe_text(record['effective_date'])}",
            f"   - **Meeting:** {meeting}",
            f"   - **Source:** Reference {number}",
            "",
        ])

    lines.append(
        "*Dates reflect the indexed Indico metadata "
        "and may correspond to the associated meeting date. "
        "Results are limited to indexed presentations.*"
    )

    return "\n".join(lines)


def stream_metadata_answer(result):
    """Use the existing AskDUNE streaming protocol."""

    yield "STATUS:PROCESSING"

    yield format_metadata_answer(result)

    references = list(
        dict.fromkeys(result["references"])
    )[:3]

    if references:
        sources = [
            {"url": url}
            for url in references
        ]

        yield "SOURCES: " + json.dumps(sources)
