import pytest

from rag_tts_app.services.ordered_buffer import OrderedResultBuffer, OrderedStreamBuffer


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


def test_stream_pieces_of_current_segment_pass_through():
    buf = OrderedStreamBuffer()
    assert buf.push(0, "a0") == ["a0"]
    assert buf.push(1, "b0") == []          # segment 1 waits for segment 0
    assert buf.push(0, "a1") == ["a1"]
    assert buf.close(0) == ["b0"]           # segment 1 becomes current: its held piece goes out
    assert buf.push(1, "b1") == ["b1"]


def test_stream_releases_closed_later_segments_in_order():
    buf = OrderedStreamBuffer()
    buf.push(2, "c0"); buf.close(2)
    buf.push(1, "b0"); buf.close(1)
    assert buf.pending_count == 2
    assert buf.push(0, "a0") == ["a0"]
    assert buf.close(0) == ["b0", "c0"]
    assert buf.next_expected == 3 and buf.pending_count == 0


def test_stream_rejects_items_after_close():
    buf = OrderedStreamBuffer()
    buf.close(0)
    with pytest.raises(ValueError):
        buf.push(0, "late")
