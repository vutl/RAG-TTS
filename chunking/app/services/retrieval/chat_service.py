from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import AsyncIterator

from app.core.config import get_settings
from app.domain import DocumentStatus, RetrievalResult
from app.services.document.document_service import DocumentService
from app.services.prompt.system_prompt_service import SystemPromptService
from app.services.workspace.workspace_service import WorkspaceService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChatResult:
    answer: str
    images: list[str] = field(default_factory=list)
    source_collections: list[str] = field(default_factory=list)
    source_document_ids: list[str] = field(default_factory=list)
    workspace_id: str | None = None


@dataclass(slots=True)
class PreparedChat:
    inputs: dict
    collections: list[str]
    document_ids: list[str]
    workspace_id: str | None


def _result_from_state(final_state: dict, prepared: PreparedChat) -> ChatResult:
    selected_ids = final_state.get("selected_image_ids", [])
    image_data_map = final_state.get("image_base64_map", {})
    images = [image_data_map[img_id] for img_id in selected_ids if img_id in image_data_map]
    source_document_ids = _extract_source_document_ids(
        final_state.get("retrieval_result"),
        fallback=prepared.document_ids,
    )
    return ChatResult(
        answer=final_state.get(
            "generation",
            "Xin lỗi, đã có lỗi xảy ra và tôi không thể tạo câu trả lời.",
        ),
        images=images,
        source_collections=prepared.collections,
        source_document_ids=source_document_ids,
        workspace_id=final_state.get("workspace_id") or prepared.workspace_id,
    )


class ChatService:
    def __init__(
        self,
        *,
        system_prompt_service: SystemPromptService,
        workspace_service: WorkspaceService,
        document_service: DocumentService,
    ) -> None:
        self.system_prompt_service = system_prompt_service
        self.workspace_service = workspace_service
        self.document_service = document_service

    def prepare_chat(
        self,
        *,
        question: str,
        system_prompt_id: str,
        history: list[tuple[str, str]],
        workspace_id: str | None = None,
        document_ids: list[str] | None = None,
        collections: list[str] | None = None,
    ) -> PreparedChat:
        """Validate the request and build the graph inputs.

        Raises KeyError (unknown system prompt) or ValueError (nothing indexed to query) before any
        LLM work, so the HTTP layer can still answer 404/400 for streaming requests.
        """
        prompt_data = self.system_prompt_service.get_by_id(system_prompt_id)
        if not prompt_data:
            raise KeyError(
                f"Không tìm thấy system prompt với ID '{system_prompt_id}'."
            )

        resolved_collections, resolved_document_ids, resolved_workspace_id = (
            self._resolve_target_collections(
                workspace_id=workspace_id,
                document_ids=document_ids or [],
                collections=collections or [],
            )
        )

        if not resolved_collections:
            raise ValueError(
                "Không tìm thấy document đã index để truy vấn. "
                "Hãy truyền workspace_id hoặc document_ids hợp lệ."
            )

        inputs = {
            "question": question,
            "workspace_id": resolved_workspace_id or "",
            "collections": resolved_collections,
            "document_ids": resolved_document_ids,
            "history": history,
            "system_prompt": prompt_data["prompt"],
            "retry_system_prompt": self._optional_prompt(get_settings().REFUSAL_RETRY_PROMPT_ID),
            "small_talk_system_prompt": self._optional_prompt(get_settings().SMALL_TALK_PROMPT_ID),
            "selected_image_ids": [],
            "context": "",
            "citations": [],
            "image_refs": [],
            "image_base64_map": {},
        }
        return PreparedChat(
            inputs=inputs,
            collections=resolved_collections,
            document_ids=resolved_document_ids,
            workspace_id=resolved_workspace_id,
        )

    def _optional_prompt(self, prompt_id: str) -> str:
        """Text of a prompt named in the settings; "" when unset or missing (the feature is off)."""
        if not prompt_id:
            return ""
        data = self.system_prompt_service.get_by_id(prompt_id)
        if not data:
            logger.warning("System prompt '%s' from the settings does not exist", prompt_id)
            return ""
        return data["prompt"]

    async def chat(
        self,
        *,
        question: str,
        system_prompt_id: str,
        history: list[tuple[str, str]],
        workspace_id: str | None = None,
        document_ids: list[str] | None = None,
        collections: list[str] | None = None,
    ) -> ChatResult:
        prepared = self.prepare_chat(
            question=question,
            system_prompt_id=system_prompt_id,
            history=history,
            workspace_id=workspace_id,
            document_ids=document_ids,
            collections=collections,
        )

        from app.bot.graph import app as langgraph_app

        final_state = await langgraph_app.ainvoke(prepared.inputs)
        return _result_from_state(final_state, prepared)

    async def stream_prepared_chat(
        self, prepared: PreparedChat
    ) -> AsyncIterator[tuple[str, str | ChatResult]]:
        """Yield ("delta", text) as the answer is generated, then ("result", ChatResult)."""
        from app.bot.streaming import stream_chat_graph

        async for event in stream_chat_graph(prepared.inputs):
            if "delta" in event:
                yield "delta", event["delta"]
            elif "final_state" in event:
                yield "result", _result_from_state(event["final_state"], prepared)

    def _resolve_target_collections(
        self,
        *,
        workspace_id: str | None,
        document_ids: list[str],
        collections: list[str],
    ) -> tuple[list[str], list[str], str | None]:
        if collections:
            deduped = _unique_non_empty(collections)
            return deduped, [], workspace_id

        cleaned_document_ids = _unique_non_empty(document_ids)
        documents = []
        inferred_workspace_id = workspace_id

        if cleaned_document_ids:
            for document_id in cleaned_document_ids:
                document = self.document_service.get_document(document_id)
                if document is None:
                    continue
                if workspace_id and document.workspace_id != workspace_id:
                    continue
                if document.status is not DocumentStatus.INDEXED:
                    continue
                documents.append(document)
                inferred_workspace_id = inferred_workspace_id or document.workspace_id

        if documents:
            resolved_collections = []
            resolved_document_ids = []
            workspace_cache = {}
            for document in documents:
                workspace = workspace_cache.get(document.workspace_id)
                if workspace is None:
                    workspace = self.workspace_service.get_workspace(document.workspace_id)
                    workspace_cache[document.workspace_id] = workspace
                if workspace is None:
                    continue

                collection_name = workspace.collection_name.strip()
                if not collection_name:
                    continue
                resolved_collections.append(collection_name)
                resolved_document_ids.append(document.document_id)

            return (
                _unique_non_empty(resolved_collections),
                _unique_non_empty(resolved_document_ids),
                inferred_workspace_id,
            )

        if workspace_id:
            workspace = self.workspace_service.get_workspace(workspace_id)
            if workspace is None:
                raise ValueError(f"Không tìm thấy workspace '{workspace_id}'.")
            collection_name = workspace.collection_name.strip()
            if not collection_name:
                raise ValueError(
                    f"Workspace '{workspace_id}' chưa có collection hợp lệ để truy vấn."
                )
            return [collection_name], [], workspace_id

        return [], [], inferred_workspace_id


def _unique_non_empty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _extract_source_document_ids(
    retrieval_result: RetrievalResult | None,
    *,
    fallback: list[str],
) -> list[str]:
    if retrieval_result is None:
        return _unique_non_empty(fallback)

    document_ids = [
        chunk.document_id
        for chunk in retrieval_result.chunks
        if chunk.document_id.strip()
    ]
    return _unique_non_empty(document_ids) or _unique_non_empty(fallback)
