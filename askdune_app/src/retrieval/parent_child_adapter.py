"""Compatibility adapter for the AskDUNE answer-generation pipeline."""

from typing import Any


def format_parent_child_results(
    result: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Convert unified retrieval results to (context snippets, URLs)."""

    snippets = []
    references = []
    seen_urls = set()

    reference_numbers = {
        reference["url"]: number
        for number, reference in enumerate(
            result.get("references", []), start=1
        )
    }

    for context in result.get("contexts", []):
        parent = context["parent"]
        source = context["source"]

        title = (
            parent.get("presentation_title")
            or parent.get("title")
            or parent.get("document_title")
            or "Untitled document"
        )

        text = (
            parent.get("cleaned_text")
            or parent.get("text")
            or parent.get("content")
            or ""
        )

        if not text:
            raise ValueError(
                f"Reconstructed {source} parent has no text: {title}"
            )

        if context.get("hybrid_mode"):
            person = context["hybrid_person"]
            record = context.get("verified_person_record")
            url = context["reference_url"]
            reference_number = reference_numbers[url]

            metadata_lines = [
                f"Source: {source}",
                f"Source Reference: {reference_number}",
                f"Title: {title}",
                f"URL: {url}",
                f"Requested person: {person}",
            ]

            if record is not None:
                metadata_lines.append(
                    "Indexed date: "
                    + str(
                        record.get("effective_date")
                        or "Unknown"
                    )
                )

                if source == "indico":
                    metadata_lines.extend([
                        f"Verified speaker: {person}",
                        "Indexed speakers: "
                        + str(record.get("speaker_name") or ""),
                        "Meeting: "
                        + str(record.get("meeting_name") or ""),
                        "Date may represent the associated meeting date.",
                    ])

                else:
                    metadata_lines.extend([
                        f"Verified author: {person}",
                        "Number of indexed authors: "
                        + str(record.get("author_count", 1)),
                        "Authorship alone does not establish "
                        "that this person presented the material.",
                    ])

            else:
                metadata_lines.append(
                    "Supplementary evidence: the requested "
                    "person is not verified by the eligible "
                    "speaker or author metadata."
                )

            metadata_lines.extend([
                "Attribution guidance: distinguish verified "
                "speaker evidence, authorship, and supplementary "
                "content. Do not attribute statements to a person "
                "without supporting evidence. Respect requested "
                "date constraints and cite the corresponding "
                "Source Reference number.",
                "",
                "Document content:",
                str(text),
            ])

            snippets.append("\n".join(metadata_lines))
            continue

        snippets.append(
            f"Source: {source}\n"
            f"Title: {title}\n\n"
            f"{text}"
        )

    for reference in result.get("references", []):
        url = reference.get("url", "")

        if url and url not in seen_urls:
            references.append(url)
            seen_urls.add(url)

    return snippets, references
