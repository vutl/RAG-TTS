import io
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from rag_tts_app.services.asr_zipformer_service import decode_audio_bytes


def _tone(sr: int, seconds: float = 1.0, channels: int = 1) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    x = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def _wav_bytes(data: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_wav_16k_mono_passes_through():
    out = decode_audio_bytes(_wav_bytes(_tone(16000), 16000))
    assert out.dtype == np.float32
    assert len(out) == 16000


def test_wav_48k_stereo_is_downmixed_and_resampled():
    out = decode_audio_bytes(_wav_bytes(_tone(48000, channels=2), 48000))
    assert out.ndim == 1
    assert abs(len(out) - 16000) <= 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_webm_opus_goes_through_ffmpeg():
    wav = _wav_bytes(_tone(48000), 48000)
    webm = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"],
        input=wav, capture_output=True, check=True,
    ).stdout
    out = decode_audio_bytes(webm)
    assert abs(len(out) / 16000 - 1.0) < 0.1


def test_garbage_raises_a_clear_error():
    with pytest.raises(RuntimeError):
        decode_audio_bytes(b"not audio at all")
