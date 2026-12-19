from rag_tts_app.services.speech_text import to_speech_text


def test_bold_bullet_from_real_rag_answer():
    raw = "- **Thông báo**: Thông báo về tình huống khẩn cấp thông qua hệ thống nội bộ."
    assert to_speech_text(raw) == "Thông báo: Thông báo về tình huống khẩn cấp thông qua hệ thống nội bộ."


def test_list_items_get_a_pause_between_them():
    raw = "Các bước:\n- Báo cáo chỉ huy\n- Sơ tán công nhân\n- Gọi cứu hộ"
    assert to_speech_text(raw) == "Các bước: Báo cáo chỉ huy. Sơ tán công nhân. Gọi cứu hộ"


def test_numbered_list_keeps_number():
    assert to_speech_text("1. Mở cổng\n2) Quẹt thẻ") == "1, Mở cổng. 2, Quẹt thẻ"


def test_heading_italic_code_and_link():
    raw = "### Hướng dẫn\nNhấn *Lưu* rồi chạy `start.sh`, xem [tài liệu](https://example.com/doc)."
    assert to_speech_text(raw) == "Hướng dẫn. Nhấn Lưu rồi chạy start.sh, xem tài liệu."


def test_split_emphasis_across_segments():
    # The aggregator can cut inside **...**; each half is cleaned on its own.
    assert to_speech_text("Hệ thống **Smart") == "Hệ thống Smart"
    assert to_speech_text("Gate** hoạt động 24/7.") == "Gate hoạt động 24/7."


def test_table_rows_become_comma_separated():
    raw = "| Tên | Vai trò |\n|---|---|\n| Đội A | Cứu hộ |"
    assert to_speech_text(raw) == "Tên, Vai trò. Đội A, Cứu hộ"


def test_plain_text_and_snake_case_unchanged():
    raw = "Giá trị max_seq_length là 256, không đổi."
    assert to_speech_text(raw) == raw


def test_markup_only_segment_becomes_empty():
    assert to_speech_text("---") == ""
    assert to_speech_text("**") == ""
    assert to_speech_text("") == ""


def test_image_tags_echoed_from_context_are_dropped():
    assert to_speech_text("Xin lỗi, tài liệu hiện có không có thông tin này.\n\n[Ảnh 1 - ID: IMG_1]") == (
        "Xin lỗi, tài liệu hiện có không có thông tin này."
    )
    assert to_speech_text("Xem sơ đồ [DISPLAY_IMAGES: IMG_2] bên dưới.") == "Xem sơ đồ bên dưới."
    # a figure reference in a sentence is content, not a tag
    assert to_speech_text("Theo Hình 1.5, có sáu bước.") == "Theo Hình 1.5, có sáu bước."


def test_pronunciation_lexicon_parses_and_replaces_whole_words():
    from rag_tts_app.services.speech_text import parse_lexicon

    lexicon = parse_lexicon("# comment\nACME = ác mi  # company\nCloud Desk = clao đét\nno equals sign\n")
    assert lexicon == [("Cloud Desk", "clao đét"), ("ACME", "ác mi")]
    assert (
        to_speech_text("**Công ty ACME** dùng cloud  desk; ACMEX giữ nguyên.", lexicon)
        == "Công ty ác mi dùng clao đét; ACMEX giữ nguyên."
    )
    assert to_speech_text("Không có tên riêng.", []) == "Không có tên riêng."


def test_non_streaming_synthesize_speaks_clean_text_but_returns_raw_answer(tmp_path):
    from types import SimpleNamespace

    from rag_tts_app.core.settings import Settings
    from rag_tts_app.schemas.rag_tts import SynthesizeRequest
    from rag_tts_app.services.rag_tts_service import RagTtsService

    spoken = []
    tts = SimpleNamespace(infer=lambda text, **kw: spoken.append(text) or [0.0], save=lambda audio, path: None)
    svc = RagTtsService(Settings(output_dir=tmp_path))
    svc.tts_lexicon = [("ACME", "ác mi")]
    svc.initialize = lambda: SimpleNamespace(tts=tts)
    svc._choose_voice = lambda runtime, voice_id: ("v", None)

    raw = "**Bước 1:** Liên hệ ACME.\n\n| Tên | Số |\n|---|---|\n| A | 1 |"
    res = svc.synthesize(SynthesizeRequest(answer=raw, max_answer_chars=0))
    assert res.answer == raw
    assert spoken == ["Bước 1: Liên hệ ác mi. Tên, Số. A, 1"]
