"""Test setup: stub heavy ML packages so pipeline logic can be tested on a laptop
without torch / torchaudio / model weights."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for name in ("torch", "torchaudio", "huggingface_hub"):
    if importlib.util.find_spec(name) is None:
        stub = types.ModuleType(name)
        if name == "huggingface_hub":
            stub.snapshot_download = lambda *a, **k: None  # type: ignore[attr-defined]
        sys.modules[name] = stub
