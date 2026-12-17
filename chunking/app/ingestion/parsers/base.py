from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

from app.domain import ParsedDocument

class BaseParser(ABC):
    parser_name = "base"

    @abstractmethod
    async def parse_document(
        self,
        input_path: str,
        output_path: str,
        min_text_length: int = 100,
        *,
        document_id: str = "legacy-document",
        workspace_id: str = "legacy-workspace",
    ) -> ParsedDocument:
        """Parse a document and return a ParsedDocument."""
        raise NotImplementedError

    async def parse(
        self,
        input_path: str,
        output_path: str,
        min_text_length: int = 100,
    ) -> Dict[str, Any]:
        """Legacy compatibility API returning the previous dict shape."""
        parsed = await self.parse_document(
            input_path=input_path,
            output_path=output_path,
            min_text_length=min_text_length,
            document_id=Path(input_path).stem,
            workspace_id="legacy-workspace",
        )
        return parsed.to_legacy_result()
