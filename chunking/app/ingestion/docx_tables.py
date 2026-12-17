from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


def _normalize_row(row: Sequence[str]) -> list[str]:
    return [str(cell).strip().replace("\n", " ") for cell in row]


def table_rows_to_markdown(rows: Sequence[Sequence[str]]) -> str:
    """Render primitive table rows to Markdown."""
    if not rows:
        return ""

    normalized_rows = [_normalize_row(row) for row in rows]
    header_cells = normalized_rows[0]
    markdown_lines = [
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(["---"] * len(header_cells)) + " |",
    ]

    for row in normalized_rows[1:]:
        markdown_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(markdown_lines)


def chunk_table_rows_by_section(
    rows: Sequence[Sequence[str]],
    main_title: str,
) -> list[dict[str, Any]]:
    if len(rows) < 2:
        return []

    normalized_rows = [_normalize_row(row) for row in rows]
    header_row = normalized_rows[0]
    data_rows = normalized_rows[1:]
    section_start_indices: list[int] = []

    for index, row in enumerate(data_rows):
        if not row:
            continue
        first_col_val = row[0]
        if re.match(r"^\d+\.\d+\.\d+$", first_col_val):
            section_start_indices.append(index)

    if not section_start_indices:
        return []

    chunks: list[dict[str, Any]] = []
    for i, start_index_in_data in enumerate(section_start_indices):
        end_index_in_data = (
            section_start_indices[i + 1]
            if i + 1 < len(section_start_indices)
            else len(data_rows)
        )
        section_rows = data_rows[start_index_in_data:end_index_in_data]
        if not section_rows:
            continue

        first_section_row = section_rows[0]
        section_id = first_section_row[0] if len(first_section_row) > 0 else ""
        section_name = first_section_row[1] if len(first_section_row) > 1 else ""
        markdown_content = table_rows_to_markdown([header_row, *section_rows])
        if not markdown_content:
            continue

        chunks.append(
            {
                "title": main_title,
                "content": markdown_content,
                "metadata": {
                    "section_id": section_id,
                    "section_name": section_name,
                },
            }
        )

    return chunks
