import pytest

from rag_tts_app.services.ordered_buffer import OrderedResultBuffer


def test_in_order_passes_through():
    buf = OrderedResultBuffer()
    assert buf.push(0, "a") == ["a"]
    assert buf.push(1, "b") == ["b"]


def test_out_of_order_is_held_then_released_as_a_run():
    buf = OrderedResultBuffer()
    assert buf.push(2, "c") == []
    assert buf.push(1, "b") == []
    assert buf.pending_count == 2
    assert buf.push(0, "a") == ["a", "b", "c"]
    assert buf.next_expected == 3
    assert buf.pending_count == 0


def test_duplicate_or_stale_is_rejected():
    buf = OrderedResultBuffer()
    buf.push(0, "a")
    with pytest.raises(ValueError):
        buf.push(0, "again")
