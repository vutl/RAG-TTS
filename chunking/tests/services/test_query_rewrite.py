"""QUERY_REWRITE_MIN_WORDS: long spoken questions are rewritten before retrieval and answering."""
import asyncio

from app.bot import nodes

LONG = " ".join(["tôi làm ở công ty và công ty quy định như sau"] * 4) + " vậy có đúng luật không"


class S:
    QUERY_REWRITE_MIN_WORDS = 25
    QUERY_REWRITE_KEEP_ORIGINAL = True
    TEXT_TOP_K = 3
    TEXT_SEARCH_INCLUDE_IMAGES = False


def _settings(monkeypatch, **kw):
    s = type("S2", (S,), kw)()
    monkeypatch.setattr(nodes, "get_settings", lambda: s)


def _llm(monkeypatch, reply, calls):
    async def fake(prompt, max_tokens=8192):
        calls.append((prompt, max_tokens))
        return reply
    monkeypatch.setattr(nodes, "generate_llm_response_async", fake)


def test_short_question_makes_no_llm_call(monkeypatch):
    calls = []
    _settings(monkeypatch)
    _llm(monkeypatch, "unused", calls)
    assert asyncio.run(nodes.rewrite_long_question("Thời gian thử việc tối đa là bao lâu?")) == ""
    assert calls == []


def test_disabled_by_default_value(monkeypatch):
    calls = []
    _settings(monkeypatch, QUERY_REWRITE_MIN_WORDS=0)
    _llm(monkeypatch, "unused", calls)
    assert asyncio.run(nodes.rewrite_long_question(LONG)) == ""
    assert calls == []


def test_long_question_is_rewritten(monkeypatch):
    calls = []
    _settings(monkeypatch)
    _llm(monkeypatch, '"Quy định này của công ty có đúng luật không?"', calls)
    assert asyncio.run(nodes.rewrite_long_question(LONG)) == "Quy định này của công ty có đúng luật không?"
    assert len(calls) == 1 and LONG in calls[0][0] and calls[0][1] <= 200


def test_llm_error_or_longer_rewrite_falls_back(monkeypatch):
    for reply in (nodes.LLM_ERROR_MESSAGE, "", LONG + " thêm"):
        _settings(monkeypatch)
        _llm(monkeypatch, reply, [])
        assert asyncio.run(nodes.rewrite_long_question(LONG)) == ""


def test_retrieval_and_prompt_use_rewrite(monkeypatch):
    _settings(monkeypatch, QUERY_REWRITE_KEEP_ORIGINAL=True)
    _llm(monkeypatch, "Quy định này có đúng luật không?", [])
    seen = {}

    class Retriever:
        async def retrieve(self, question, **kw):
            seen["question"] = question
            return nodes.RetrievalResult.empty(question)

    monkeypatch.setattr(nodes, "get_retriever_service", lambda: Retriever())
    state = {"question": LONG, "collections": ["c1"], "history": [], "route_decision": "rag"}
    state.update(asyncio.run(nodes.retrieve_text_node(state)))
    assert seen["question"] == "Quy định này có đúng luật không?"
    assert state["search_question"] == "Quy định này có đúng luật không?"
    prompt = nodes.build_rag_prompt(state)
    assert "Quy định này có đúng luật không?\n(Nguyên văn lời hỏi: " + LONG + ")" in prompt

    _settings(monkeypatch, QUERY_REWRITE_KEEP_ORIGINAL=False)
    prompt = nodes.build_rag_prompt(state)
    assert "Quy định này có đúng luật không?" in prompt and "Nguyên văn" not in prompt


def test_short_question_prompt_unchanged(monkeypatch):
    _settings(monkeypatch)
    state = {"question": "Kết hôn được nghỉ mấy ngày?", "history": [], "search_question": "", "context": "x"}
    assert "### CÂU HỎI:\nKết hôn được nghỉ mấy ngày?\n" in nodes.build_rag_prompt(state)
