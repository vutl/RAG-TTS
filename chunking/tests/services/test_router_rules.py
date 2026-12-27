"""ROUTER_MODE=rules: in-scope questions must reach retrieval; only small talk goes to general."""
import asyncio

import pytest

from app.bot import nodes
from app.bot.nodes import rule_route


@pytest.mark.parametrize("question", [
    "Thời gian thử việc tối đa là bao lâu?",          # the LLM router sent this to "general"
    "Kết hôn thì được nghỉ mấy ngày?",
    "Chào bạn, cho tôi hỏi người lao động được nghỉ phép năm bao nhiêu ngày?",
    "Giá vàng hôm nay là bao nhiêu?",                  # retrieval finds nothing, prompt refuses
    "Alo, nghỉ phép năm bao nhiêu ngày?",              # short question behind a greeting
    "chào bạn lương thử việc bao nhiêu",
    "Hi, tôi muốn nghỉ việc",
])
def test_questions_go_to_rag(question):
    assert rule_route(question) == "rag"


@pytest.mark.parametrize("question", ["Xin chào", "chào bạn!", "Cảm ơn nhé", "Bạn là ai?", "tạm biệt",
                                      "xin chào bạn là ai", "Chào em, em tên là gì?", "cảm ơn bạn rất nhiều ạ",
                                      "chào bạn tôi là Nam", "bạn làm được gì"])
def test_small_talk_goes_to_general(question):
    assert rule_route(question) == "general"


def test_image_requests():
    assert rule_route("Cho tôi xem sơ đồ thoát hiểm") == "rag_with_images"


def test_rules_mode_makes_no_llm_call(monkeypatch):
    class S:
        ROUTER_MODE = "rules"

    async def no_llm(*_a, **_k):
        raise AssertionError("router must not call the LLM in rules mode")

    monkeypatch.setattr(nodes, "get_settings", lambda: S())
    monkeypatch.setattr(nodes, "generate_llm_response_async", no_llm)
    state = {"question": "Thời gian thử việc tối đa là bao lâu?", "collections": ["c1"]}
    assert asyncio.run(nodes.route_question(state)) == {"route_decision": "rag"}


def test_text_route_prompt_does_not_ask_for_image_directive():
    state = {"history": [], "context": "Điều 115. Nghỉ việc riêng ...", "question": "Kết hôn nghỉ mấy ngày?",
             "system_prompt": "", "route_decision": "rag"}
    assert "chỉ thị hiển thị ảnh" not in nodes.build_rag_prompt(state)
    state["route_decision"] = "rag_with_images"
    assert "chỉ thị hiển thị ảnh" in nodes.build_rag_prompt(state)


def test_text_top_k_sets_retrieved_and_prompt_chunks(monkeypatch):
    """TEXT_TOP_K controls both how many chunks are retrieved and how many reach the prompt."""
    seen = {}

    class S:
        TEXT_TOP_K = 3
        TEXT_SEARCH_INCLUDE_IMAGES = False
        QUERY_REWRITE_MIN_WORDS = 0

    class FakeRetriever:
        async def retrieve(self, **kwargs):
            seen["final_k"] = kwargs["final_k"]
            return nodes.RetrievalResult.empty(kwargs["question"])

    def fake_build(result, **kwargs):
        seen["max_chunks"] = kwargs["max_chunks"]
        return nodes.ContextBuildResult(text="", citations=[], images=[])

    monkeypatch.setattr(nodes, "get_settings", lambda: S())
    monkeypatch.setattr(nodes, "get_retriever_service", lambda: FakeRetriever())
    monkeypatch.setattr(nodes.CONTEXT_BUILDER, "build", fake_build)
    asyncio.run(nodes.retrieve_text_node({"question": "Kết hôn nghỉ mấy ngày?", "collections": ["c1"]}))
    assert seen == {"final_k": 3, "max_chunks": 3}
