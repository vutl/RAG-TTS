from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import fitz


@dataclass(slots=True)
class DocumentProfile:
    input_path: str
    file_type: str
    extension: str
    is_supported: bool
    page_count: int = 0
    has_text_layer: bool = False
    likely_scanned: bool = False
    parser_key: str = ""
    warnings: list[str] = field(default_factory=list)


class DocumentInspector:
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

    def inspect(self, input_path: str) -> DocumentProfile:
        path = Path(input_path)
        extension = path.suffix.lower()
        is_supported = extension in self.SUPPORTED_EXTENSIONS

        profile = DocumentProfile(
            input_path=str(path),
            file_type=extension.lstrip("."),
            extension=extension,
            is_supported=is_supported,
            parser_key=extension,
        )

        if not is_supported:
            profile.warnings.append(f"Unsupported extension: {extension}")
            return profile

        if extension == ".pdf":
            self._inspect_pdf(path, profile)
        elif extension == ".docx":
            profile.parser_key = ".docx"
        elif extension == ".txt":
            profile.parser_key = ".txt"

        return profile

    def _inspect_pdf(self, path: Path, profile: DocumentProfile) -> None:
        try:
            with fitz.open(path) as doc:
                profile.page_count = len(doc)
                sample_pages = min(len(doc), 3)
                extracted_chars = 0
                for page_index in range(sample_pages):
                    text = doc[page_index].get_text("text").strip()
                    extracted_chars += len(text)

                profile.has_text_layer = extracted_chars > 50
                profile.likely_scanned = not profile.has_text_layer
                profile.parser_key = ".pdf_scan" if profile.likely_scanned else ".pdf"

                if profile.likely_scanned:
                    profile.warnings.append(
                        "PDF appears to have little or no text layer; switching to Docling scanned-PDF parser."
                    )
        except Exception as exc:
            profile.warnings.append(f"Failed to inspect PDF: {exc}")
