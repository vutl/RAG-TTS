from rag_tts_app.services.asr_hotwords import (
    apply_canonical,
    parse_terms,
    sherpa_hotword_lines,
    spoken_form,
)


def test_spoken_form_splits_camel_case_and_digits():
    assert spoken_form("CloudDesk") == "cloud desk"
    assert spoken_form("Wifi6") == "wifi 6"
    assert spoken_form("e-Office") == "e office"
    # Vietnamese uppercase letters are not CamelCase boundaries.
    assert spoken_form("HOẠCH") == "hoạch"


def test_parse_terms_comments_and_explicit_spoken_forms():
    terms = parse_terms(
        """
        # product names
        CloudDesk            # derived spoken form
        OTP | ô tê pê | otp
        """
    )
    assert [(t.canonical, t.spoken) for t in terms] == [
        ("CloudDesk", ("cloud desk",)),
        ("OTP", ("ô tê pê", "otp")),
    ]


def test_hotword_lines_are_uppercase_for_the_model_vocabulary():
    terms = parse_terms("CloudDesk\nOTP | ô tê pê")
    assert sherpa_hotword_lines(terms) == ["CLOUD DESK", "Ô TÊ PÊ"]


def test_apply_canonical_replaces_whole_words_only():
    terms = parse_terms("CloudDesk\nOTP | ô tê pê")
    assert (
        apply_canonical("làm thế nào để đăng nhập vào hệ thống cloud desk", terms)
        == "làm thế nào để đăng nhập vào hệ thống CloudDesk"
    )
    assert apply_canonical("nhập mã ô tê pê  được gửi", terms) == "nhập mã OTP  được gửi"
    assert apply_canonical("cloud desktop", terms) == "cloud desktop"
    assert apply_canonical("không có gì", terms) == "không có gì"


def test_apply_canonical_prefers_the_longest_spoken_form():
    terms = parse_terms("CloudDesk\nCloudDesk Pro | cloud desk pro")
    assert apply_canonical("bản cloud desk pro mới", terms) == "bản CloudDesk Pro mới"
