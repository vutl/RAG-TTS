// Live voice client: mic -> 16 kHz PCM16 frames over WebSocket; plays TTS chunks; barge-in.
(() => {
  const $ = (id) => document.getElementById(id);
  const TARGET_RATE = 16000;
  const FRAME_SAMPLES = 1600; // 100 ms at 16 kHz

  // AudioWorklet: downsample to 16 kHz (box-filter + linear interpolation), emit Int16 frames.
  const WORKLET = `
  class PcmSender extends AudioWorkletProcessor {
    constructor(opts) {
      super();
      this.ratio = sampleRate / ${TARGET_RATE};
      this.pos = 0; this.prev = 0; this.out = new Int16Array(${FRAME_SAMPLES}); this.n = 0;
      this.win = Math.max(1, Math.round(this.ratio)); this.hist = new Float32Array(this.win); this.h = 0; this.sum = 0;
    }
    process(inputs) {
      const ch = inputs[0] && inputs[0][0];
      if (!ch) return true;
      for (let i = 0; i < ch.length; i++) {
        // moving average as a crude anti-alias low-pass before decimation
        this.sum += ch[i] - this.hist[this.h]; this.hist[this.h] = ch[i]; this.h = (this.h + 1) % this.win;
        const cur = this.sum / this.win;
        while (this.pos <= 1) {
          const v = this.prev + (cur - this.prev) * this.pos;
          this.out[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
          if (this.n === this.out.length) { this.port.postMessage(this.out.buffer.slice(0)); this.n = 0; }
          this.pos += this.ratio;
        }
        this.pos -= 1; this.prev = cur;
      }
      return true;
    }
  }
  registerProcessor('pcm-sender', PcmSender);`;

  let ws, micCtx, micStream, node, playCtx;
  let playing = [];      // scheduled AudioBufferSourceNodes (for barge-in)
  let nextTime = 0;
  // TTS audio arrives as many short pieces. decodeAudioData is async, so pieces are decoded
  // one after another (playChain) or a short piece could be scheduled before a longer one.
  let playChain = Promise.resolve();
  let playGen = 0;       // bumped on barge-in / new turn: pending pieces of the old turn are dropped
  let activeTurn = null;
  let botEl = null;
  let bargeIn = true;    // the value this session was started with (the server keeps it too)

  const setStatus = (s) => { $("status").textContent = s; };
  const log = (cls, text) => {
    const div = document.createElement("div"); div.className = cls; div.textContent = text;
    $("log").appendChild(div); $("log").scrollTop = $("log").scrollHeight; return div;
  };
  const ms = (v) => (v == null ? "–" : `${Math.round(v)} ms`);

  function stopPlayback() {
    playGen += 1;
    for (const s of playing) { try { s.stop(); } catch (_) {} }
    playing = []; nextTime = 0;
  }

  function interruptAnswer() {
    stopPlayback();
    if (activeTurn !== null && botEl) botEl.textContent += "  [interrupted]";
    activeTurn = null;   // ignore what the server still sends for this answer
  }

  function queueChunk(b64) {
    const gen = playGen;
    playChain = playChain.then(() => playChunk(b64, gen)).catch((e) => console.warn("playback:", e));
  }

  async function playChunk(b64, gen) {
    if (gen !== playGen) return;
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await playCtx.decodeAudioData(bytes.buffer);
    if (gen !== playGen) return;
    const src = playCtx.createBufferSource();
    src.buffer = buf; src.connect(playCtx.destination);
    const at = Math.max(playCtx.currentTime + 0.02, nextTime);
    src.start(at); nextTime = at + buf.duration;
    playing.push(src);
    src.onended = () => { playing = playing.filter((x) => x !== src); };
  }

  function onMessage(ev) {
    const m = JSON.parse(ev.data);
    switch (m.type) {
      case "ready": setStatus(`listening (${m.backend}, vad=${m.vad || "-"})`); break;
      case "partial":
        $("partial").textContent = m.text;
        // The server sends barge_in only while it is still generating. TTS is faster than
        // playback, so the rest of a finished answer has to be stopped here.
        if (bargeIn && playing.length) interruptAnswer();
        break;
      case "final":
        $("partial").textContent = "";
        log("user", m.text);
        $("m_final").textContent = ms(m.lag_ms); $("m_decode").textContent = ms(m.decode_ms);
        break;
      case "turn_start": activeTurn = m.turn_id; botEl = log("bot", "…"); stopPlayback(); break;
      case "rag_delta": if (m.turn_id === activeTurn && botEl) botEl.textContent = m.answer_so_far; break;
      case "tts_chunk": if (m.turn_id === activeTurn) queueChunk(m.audio_b64); break;
      case "timing":
        if (m.step === "e2e_first_tts_chunk") $("m_e2e").textContent = ms(m.ms);
        if (m.step === "rag_first_delta") $("m_rag").textContent = ms(m.ms);
        break;
      case "barge_in": interruptAnswer(); break;
      case "error": log("meta", `error (${m.stage || ""}): ${m.message}`); break;
      case "done": if (m.turn_id == null) setStatus("closed"); break;
    }
  }

  async function start() {
    $("start-btn").disabled = true;
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    micCtx = new AudioContext();             // device rate; the worklet resamples to 16 kHz
    playCtx = playCtx || new AudioContext();
    await micCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" })));
    node = new AudioWorkletNode(micCtx, "pcm-sender");

    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}${window.API_PREFIX}/voice/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = onMessage;
    ws.onclose = () => { setStatus("closed"); cleanup(); };
    ws.onopen = () => {
      bargeIn = $("barge_in").checked;
      ws.send(JSON.stringify({
        type: "start", sample_rate: TARGET_RATE,
        workspace_id: $("workspace_id").value.trim() || undefined,
        voice_id: $("voice_id").value.trim() || undefined,
        barge_in: bargeIn,
      }));
      node.port.onmessage = (e) => { if (ws.readyState === 1) ws.send(e.data); };
      micCtx.createMediaStreamSource(micStream).connect(node);
      $("stop-btn").disabled = false;
    };
  }

  function cleanup() {
    if (node) node.disconnect();
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    if (micCtx) micCtx.close();
    node = micStream = micCtx = null;
    $("start-btn").disabled = false; $("stop-btn").disabled = true;
  }

  $("start-btn").onclick = () => start().catch((e) => { setStatus(`error: ${e.message}`); cleanup(); });
  $("stop-btn").onclick = () => {
    if (node) node.port.onmessage = null;
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "stop" }));
    setStatus("finishing…");
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
  };
})();
