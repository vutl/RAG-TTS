"""REFUSAL_RETRY_PROMPT_ID: a refused question gets one second try; other answers are untouched.
SMALL_TALK_PROMPT_ID: greetings use their own system prompt."""
import asyncio

import pytest

from app.bot import nodes, streaming

REFUSAL = "Xin lỗi, tài liệu hiện có không có thông tin này."


def _state(**kw):
    return {"question": "Hỏi?", "history": [], "system_prompt": "STRICT", "retry_system_prompt": "SECOND",
            "context": "ngữ cảnh", "collections": ["c"], "route_decision": "rag", **kw}


@pytest.fixture(autouse=True)
def searches(monkeypatch):
    calls = []

    async def fake(state, *, top_k, max_chars):
        calls.append(top_k)
        return {"context": f"{top_k} đoạn", "citations": ["mới"]}

    monkeypatch.setattr(nodes, "_retrieve_text", fake)
    return calls


def _stream(monkeypatch, state, answers):
    prompts = []

    async def fake(prompt):
        prompts.append(prompt)
        for delta in answers[len(prompts) - 1]:
            yield delta

    monkeypatch.setattr(streaming, "stream_llm_response_async", fake)

    async def run():
        return [d async for d in streaming._stream_answer(state, nodes.build_rag_prompt(state))]

    return asyncio.run(run()), prompts


def test_refusal_is_replaced_by_the_second_answer(monkeypatch, searches):
    state = _state()
    out, prompts = _stream(monkeypatch, state, [["Xin ", "lỗi, tài liệu hiện có ", "không có thông tin này", "."], ["Không ", "được."]])
    assert out == ["Không ", "được."]
    assert len(prompts) == 2 and prompts[0].startswith("STRICT") and prompts[1].startswith("SECOND")
    assert searches == [8] and "8 đoạn" in prompts[1]  # searched again, with more passages
    assert state["citations"] == ["mới"]


def test_ordinary_answer_starts_at_once_and_is_not_retried(monkeypatch, searches):
    out, prompts = _stream(monkeypatch, _state(), [["Bạn ", "được nghỉ ", "03 ngày."]])
    assert out == ["Bạn ", "được nghỉ ", "03 ngày."]
    assert len(prompts) == 1 and searches == []


def test_answer_that_only_begins_like_the_refusal_is_kept(monkeypatch):
    out, prompts = _stream(monkeypatch, _state(), [["Xin lỗi, ", "tài liệu hiện có ", "hai bản."]])
    assert "".join(out) == "Xin lỗi, tài liệu hiện có hai bản."
    assert len(prompts) == 1


@pytest.mark.parametrize("off", [{"retry_system_prompt": ""}, {"context": ""}, {"route_decision": "rag_with_images"}])
def test_no_retry_when_off_or_without_passages(monkeypatch, off):
    out, prompts = _stream(monkeypatch, _state(**off), [[REFUSAL]])
    assert out == [REFUSAL] and len(prompts) == 1


def test_second_refusal_or_error_stays_a_refusal(monkeypatch):
    for second in (REFUSAL, nodes.LLM_ERROR_MESSAGE, " "):
        out, prompts = _stream(monkeypatch, _state(), [[REFUSAL], [second]])
        assert "".join(out).strip() == REFUSAL and len(prompts) == 2


def test_non_streaming_node_does_the_same(monkeypatch):
    for answers, expected in (([REFUSAL, "Không được."], "Không được."), (["Được."], "Được."),
                              ([REFUSAL, nodes.LLM_ERROR_MESSAGE], REFUSAL), ([REFUSAL, ""], REFUSAL)):
        left = list(answers)

        async def fake(prompt, max_tokens=8192):
            return left.pop(0)

        monkeypatch.setattr(nodes, "generate_llm_response_async", fake)
        assert asyncio.run(nodes.generate_answer_node(_state()))["generation"] == expected
        assert left == []


def test_small_talk_prompt():
    state = _state(small_talk_system_prompt="CHAT")
    assert nodes.build_general_prompt(state).startswith("CHAT")
    assert nodes.build_general_prompt(_state()).startswith("STRICT")
    assert nodes.build_rag_prompt(state).startswith("STRICT")
