"""GET /tts/voices: the UI dropdown lists the model's preset voices and preselects the default."""
from types import SimpleNamespace

from rag_tts_app.core.settings import Settings
from rag_tts_app.services.rag_tts_service import RagTtsService, RuntimeState


class FakeTts:
    def list_preset_voices(self):
        return [("Tuyên (nam miền Bắc)", "Tuyen"), ("Bình (nam miền Bắc)", "Binh"), ("Ngọc (nữ miền Nam)", "Ngoc")]

    def get_preset_voice(self, voice_id):
        return SimpleNamespace(id=voice_id)


def _service(tmp_path, **kw):
    svc = RagTtsService(Settings(output_dir=tmp_path, **kw))
    svc._runtime = RuntimeState(tts=FakeTts(), selected_mode="fake", selected_kwargs={}, init_elapsed=0.0, voice_cache={})
    return svc


def test_lists_all_voices_with_code_default(tmp_path):
    out = _service(tmp_path).list_voices()
    assert [v["id"] for v in out["voices"]] == ["Tuyen", "Binh", "Ngoc"]
    assert out["voices"][2]["label"] == "Ngọc (nữ miền Nam)"
    assert out["default"] == "Binh"  # same rule as a request without voice_id


def test_configured_default_voice(tmp_path):
    assert _service(tmp_path, default_voice_id="Ngoc").list_voices()["default"] == "Ngoc"
