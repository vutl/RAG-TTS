"""RERANKER_MODE: bi_encoder (original), cross_encoder (checkpoint used as trained), none."""
import pytest

from app.services.ml.reranker_service import RerankerService


class _FakeCrossEncoder:
    def predict(self, pairs):
        # score = number of shared words between question and passage
        return [len(set(q.split()) & set(t.split())) for q, t in pairs]


def _service(mode: str) -> RerankerService:
    svc = RerankerService("unused", idle_timeout_seconds=0, mode=mode)
    return svc


def test_none_keeps_vector_order_and_never_loads_a_model():
    svc = _service("none")
    assert svc.rerank("q", ["a", "b", "c"], 2) == [0, 1]
    assert svc._model is None


def test_cross_encoder_orders_by_pair_score():
    svc = _service("cross_encoder")
    svc._model = _FakeCrossEncoder()
    texts = ["không liên quan", "đội ứng cứu khẩn cấp", "ứng cứu"]
    assert svc.rerank("đội ứng cứu khẩn cấp gồm ai", texts, 2) == [1, 2]


def test_empty_input_and_top_k_larger_than_candidates():
    svc = _service("none")
    assert svc.rerank("q", [], 5) == []
    assert svc.rerank("q", ["a"], 5) == [0]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        _service("cosine")
