from rag_tts_app.services.streaming_text_aggregator import StreamingTextAggregator


def make(**kw):
    defaults = dict(min_chars=20, max_chars=160, idle_ms=700, first_min_chars=12, first_max_chars=80)
    defaults.update(kw)
    return StreamingTextAggregator(**defaults)


def feed(agg, text, step=3):
    out = []
    for i in range(0, len(text), step):
        out += agg.add_delta(text[i : i + step])
    return out + agg.flush_all()


def test_first_segment_may_cut_at_comma_later_ones_may_not():
    agg = make()
    text = "Theo tài liệu nội bộ, quy trình gồm ba bước, mỗi bước cần một người phê duyệt. Bước một là lập hồ sơ."
    segs = feed(agg, text)
    assert segs[0] == "Theo tài liệu nội bộ,"
    # second segment runs to the full stop, ignoring the comma
    assert segs[1] == "quy trình gồm ba bước, mỗi bước cần một người phê duyệt."
    assert segs[2] == "Bước một là lập hồ sơ."


def test_vietnamese_thousand_separator_is_not_split():
    agg = make(first_min_chars=1)
    # Delta boundary falls right after "1." -- must not emit "Giá là 1."
    segs = agg.add_delta("Giá là 1.") + agg.add_delta("000.000 đồng. Tiếp theo")
    assert segs == ["Giá là 1.000.000 đồng."]


def test_max_chars_cuts_on_whitespace():
    agg = make(first_max_chars=40)
    segs = agg.add_delta("một hai ba bốn năm sáu bảy tám chín mười mười một mười hai")
    assert segs, "expected a forced cut once the first segment exceeds first_max_chars"
    assert len(segs[0]) <= 40 and not segs[0].endswith(" ")


def test_control_tokens_are_not_spoken():
    agg = make(first_min_chars=1)
    segs = agg.add_delta("<|channel|>Xin chào. ") + agg.flush_all()
    assert segs == ["Xin chào."]


def test_backward_compatible_defaults():
    agg = StreamingTextAggregator(min_chars=20, max_chars=160, idle_ms=700)
    segs = feed(agg, "Câu này ngắn, nhưng đủ dài để vượt hai mươi ký tự. Hết.")
    assert segs[0].endswith("ký tự.")
