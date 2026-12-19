import pytest

from rag_tts_app.services import rag_tts_service as svc


@pytest.mark.parametrize("has_cuda, expected_device", [(True, "cuda"), (False, "cpu")])
def test_auto_picks_v3turbo_on_available_device(monkeypatch, has_cuda, expected_device):
    monkeypatch.setattr(svc, "_has_cuda", lambda: has_cuda)
    mode, kwargs = svc._resolve_profile("auto", "auto")
    assert mode == "v3turbo"
    assert kwargs == {"device": expected_device}


def test_explicit_cpu_wins_over_cuda(monkeypatch):
    monkeypatch.setattr(svc, "_has_cuda", lambda: True)
    assert svc._resolve_profile("v3turbo", "cpu") == ("v3turbo", {"device": "cpu"})


@pytest.mark.parametrize("mode", ["fast", "legacy", "FAST"])
def test_legacy_fast_is_the_atin_lmdeploy_engine(mode):
    selected, kwargs = svc._resolve_profile(mode, "auto")
    assert selected == "fast"
    assert kwargs["backbone_repo"] == "pnnbao-ump/VieNeu-TTS"
    assert kwargs["memory_util"] == 0.3
    # a copy, so callers cannot mutate the shared defaults
    kwargs["memory_util"] = 0.9
    assert svc._resolve_profile("fast", "auto")[1]["memory_util"] == 0.3


def test_cuda_error_falls_back_to_v3turbo_cpu(monkeypatch, tmp_path):
    calls = []

    class FakeTts:
        def list_preset_voices(self):
            return [("A", "a")]

        def get_preset_voice(self, voice_id):
            return {"id": voice_id}

    def fake_vieneu(mode, **kwargs):
        calls.append((mode, kwargs))
        if kwargs.get("device") == "cuda":
            raise RuntimeError("CUDA out of memory")
        return FakeTts()

    monkeypatch.setattr(svc, "_load_vieneu_class", lambda: fake_vieneu)
    monkeypatch.setattr(svc, "_has_cuda", lambda: True)

    from rag_tts_app.core.settings import get_settings

    settings = get_settings()
    service = svc.RagTtsService(settings)
    runtime = service.initialize()

    assert [c[0] for c in calls] == ["v3turbo", "v3turbo"]
    assert runtime.selected_mode == "v3turbo"
    assert runtime.selected_kwargs["device"] == "cpu"
    assert runtime.selected_kwargs["fallback_from"] == "v3turbo:cuda_error"
