from __future__ import annotations

import json
from typing import Any, Generator

import requests


class RagStreamClient:
    def __init__(self, rag_url: str, *, read_timeout: int = 40) -> None:
        self.rag_url = rag_url
        self.read_timeout = read_timeout

    def iter_deltas(
        self,
        *,
        question: str,
        workspace_id: str,
        document_ids: list[str] | None = None,
        system_prompt_id: str = "",
        history: list[list[str]] | None = None,
        timeout: int = 120,
    ) -> Generator[str, None, None]:
        cleaned_document_ids = _string_list(document_ids)
        payload: dict[str, Any] = {
            "question": question,
            "history": _normalize_history(history),
        }
        if workspace_id.strip():
            payload["workspace_id"] = workspace_id.strip()
        if cleaned_document_ids:
            payload["document_ids"] = cleaned_document_ids
        if system_prompt_id.strip():
            payload["system_prompt_id"] = system_prompt_id.strip()

        connect_timeout = max(3, min(timeout, 20))
        read_timeout = max(5, self.read_timeout)
        with requests.post(
            self.rag_url,
            params={"stream": "true"},
            json=payload,
            timeout=(connect_timeout, read_timeout),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break

                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if event.get("done") is True:
                    break

                delta = event.get("delta")
                if isinstance(delta, str) and delta:
                    yield delta


def _normalize_history(history: list[list[str]] | None) -> list[list[str]]:
    normalized: list[list[str]] = []
    for item in history or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        user_text = str(item[0] or "").strip()
        assistant_text = str(item[1] or "").strip()
        if user_text or assistant_text:
            normalized.append([user_text, assistant_text])
    return normalized


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out
