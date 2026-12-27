"""Token streaming for the chat graph.

`app.bot.graph` runs router -> retrieve -> generate and returns the answer only when the LLM has
finished. The old `/chat?stream=true` then split that finished text into words, so the "first
token" a client saw was really the end of generation (12 s for a long answer on an RTX 2070).

`stream_chat_graph` runs the same nodes in the same order, but streams the final LLM call:
router and retrieval are awaited as before, then the answer prompt is sent with stream=True and
each delta is yielded as it arrives. The `[DISPLAY_IMAGES: ...]` instruction the RAG prompt asks
for is filtered out of the stream (it must not be spoken or shown) and parsed at the end exactly
like `generate_answer_node` does.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from app.bot.nodes import (
    build_general_prompt,
    build_rag_prompt,
    can_retry,
    parse_display_images,
    refusal_match,
    retrieve_for_retry,
    retrieve_image_node,
    retrieve_text_node,
    route_question,
)
from app.core.llm import LLM_ERROR_MESSAGE, stream_llm_response_async

_MARKER = "[display_images"


class DisplayCommandFilter:
    """Pass text through, but drop `[DISPLAY_IMAGES: ...]` even when it is split across deltas.

    A trailing piece that could be the start of the marker (e.g. "[DISP") is held back until the
    next delta shows whether it is the marker or ordinary text.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._in_command = False

    def feed(self, delta: str) -> str:
        self._pending += delta
        out: list[str] = []
        while self._pending:
            if self._in_command:
                end = self._pending.find("]")
                if end < 0:
                    self._pending = ""  # still inside the command: drop
                    break
                self._pending = self._pending[end + 1:]
                self._in_command = False
                continue

            lower = self._pending.lower()
            start = lower.find(_MARKER)
            if start >= 0:
                out.append(self._pending[:start])
                self._pending = self._pending[start + len(_MARKER):]
                self._in_command = True
                continue

            hold = self._partial_marker_suffix(lower)
            if hold:
                out.append(self._pending[:-hold])
                self._pending = self._pending[-hold:]
            else:
                out.append(self._pending)
                self._pending = ""
            break
        return "".join(out)

    def finish(self) -> str:
        """Flush held-back text at the end of the stream (an unfinished command is dropped)."""
        rest = "" if self._in_command else self._pending
        self._pending = ""
        self._in_command = False
        return rest

    @staticmethod
    def _partial_marker_suffix(lower_text: str) -> int:
        """Length of the longest suffix of the text that is a proper prefix of the marker."""
        for n in range(min(len(_MARKER) - 1, len(lower_text)), 0, -1):
            if _MARKER.startswith(lower_text[-n:]):
                return n
        return 0


async def _stream_answer(state: dict[str, Any], prompt: str) -> AsyncIterator[str]:
    """The answer's deltas. With REFUSAL_RETRY_PROMPT_ID, a refusal is replaced by a second try
    (``state`` then gets the passages of the second search).

    The first words are held back only while they could still be the refusal sentence. An ordinary
    answer differs from it at the first word or two, so it starts as early as before."""
    held = ""
    deciding = can_retry(state)
    async for delta in stream_llm_response_async(prompt):
        if not deciding:
            yield delta
            continue
        held += delta
        if refusal_match(held) == "no":
            deciding = False
            yield held
    if not deciding:
        return
    if refusal_match(held) != "yes":  # stopped in the middle of the sentence
        if held:
            yield held
        return
    retry_prompt, found = await retrieve_for_retry(state)
    state.update(found)
    said_something = False
    async for delta in stream_llm_response_async(retry_prompt):
        if delta == LLM_ERROR_MESSAGE:
            break
        said_something = said_something or bool(delta.strip())
        yield delta
    if not said_something:
        yield held


async def stream_chat_graph(inputs: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    """Yield {"delta": str} events, then one {"final_state": dict} with the same keys the graph
    would have produced (route_decision, retrieval results, generation, selected_image_ids, ...)."""
    state: dict[str, Any] = dict(inputs)
    state.update(await route_question(state))
    decision = state.get("route_decision", "rag")

    if decision == "general":
        prompt = build_general_prompt(state)
    else:
        retrieve = retrieve_image_node if decision == "rag_with_images" else retrieve_text_node
        state.update(await retrieve(state))
        prompt = build_rag_prompt(state)

    pieces: list[str] = []
    display_filter = DisplayCommandFilter() if decision != "general" else None
    source = stream_llm_response_async(prompt) if decision == "general" else _stream_answer(state, prompt)
    async for delta in source:
        pieces.append(delta)
        text = display_filter.feed(delta) if display_filter else delta
        if text:
            yield {"delta": text}
    if display_filter:
        tail = display_filter.finish()
        if tail:
            yield {"delta": tail}

    full_text = "".join(pieces)
    if decision == "general":
        state["generation"] = full_text
    else:
        state["generation"], state["selected_image_ids"] = parse_display_images(full_text)
    yield {"final_state": state}
