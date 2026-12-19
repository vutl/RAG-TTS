// Fills <select id="voice_id"> with the TTS model's preset voices (GET {API_PREFIX}/tts/voices).
// The server's default voice is preselected. If the list cannot be loaded, the only option is
// "" and the server falls back to its default voice.
(() => {
  const select = document.getElementById("voice_id");
  if (!select || select.tagName !== "SELECT") return;
  select.disabled = true;
  fetch(`${window.API_PREFIX || ""}/tts/voices`)
    .then(async (resp) => {
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || resp.statusText);
      select.innerHTML = "";
      for (const voice of data.voices) {
        const option = document.createElement("option");
        option.value = voice.id;
        option.textContent = voice.id === data.default ? `${voice.label} (default)` : voice.label;
        option.selected = voice.id === data.default;
        select.appendChild(option);
      }
    })
    .catch((err) => {
      select.innerHTML = '<option value="">default (voice list unavailable)</option>';
      console.warn("voice list:", err);
    })
    .finally(() => { select.disabled = false; });
})();
