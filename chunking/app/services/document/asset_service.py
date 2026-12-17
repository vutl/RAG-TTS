from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from functools import lru_cache
from app.services.document.document_service import DocumentService


class AssetService:
    def __init__(self, document_service: DocumentService):
        self.document_service = document_service

    def resolve_image(self, document_id: str, image_id: str) -> dict[str, Any] | None:
        document = self.document_service.get_document(document_id)
        if document is None:
            return None

        assets = document.metadata.get("assets", {}) if document.metadata else {}
        images = assets.get("images", [])
        for image in images:
            if image.get("image_id") != image_id:
                continue

            resolved_path = self._resolve_image_path(document.asset_dir, image)
            if resolved_path is None:
                return None

            return {
                **image,
                "resolved_path": str(resolved_path),
            }
        return None

    @lru_cache(maxsize=128)
    def resolve_image_base64(self, document_id: str, image_id: str) -> str | None:
        image = self.resolve_image(document_id, image_id)
        if image is None:
            return None

        resolved_path = Path(image["resolved_path"])
        if not resolved_path.exists():
            return None

        return base64.b64encode(resolved_path.read_bytes()).decode("utf-8")

    def resolve_images_base64_map(
        self,
        document_id: str,
        image_refs: list[str],
    ) -> dict[str, str]:
        result: dict[str, str] = {}
        for image_id in image_refs:
            encoded = self.resolve_image_base64(document_id, image_id)
            if encoded:
                result[image_id] = encoded
        return result

    def _resolve_image_path(
        self,
        asset_dir: str | None,
        image: dict[str, Any],
    ) -> Path | None:
        raw_path = str(image.get("file_path", "")).strip()
        if not raw_path:
            return None

        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate if candidate.exists() else None

        if asset_dir:
            resolved = Path(asset_dir) / candidate
            if resolved.exists():
                return resolved

            filename = candidate.name
            for match in Path(asset_dir).rglob(filename):
                return match

        return None
