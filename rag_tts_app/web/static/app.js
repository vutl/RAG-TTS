const form = document.getElementById("pipeline-form");
const resultBox = document.getElementById("result-box");
const statusPill = document.getElementById("status-pill");
const submitBtn = document.getElementById("submit-btn");
const audioFileInput = document.getElementById("audio_file");
const inputAudio = document.getElementById("input-audio");
const asrText = document.getElementById("asr-text");
const asrFilePath = document.getElementById("asr-file-path");
const ragText = document.getElementById("rag-text");
const ttsAudio = document.getElementById("tts-audio");
const ttsFilePath = document.getElementById("tts-file-path");
const recordBtn = document.getElementById("record-btn");
const stopBtn = document.getElementById("stop-btn");
const recordState = document.getElementById("record-state");
const workspaceInput = document.getElementById("workspace_id");
const workspaceOptions = document.getElementById("workspace-options");
const refreshWorkspacesBtn = document.getElementById("refresh-workspaces");

let mediaRecorder = null;
let recordingChunks = [];
let recordedBlob = null;
let recordedBlobName = "";
let validWorkspaceIds = [];
let streamingAudioContext = null;
let streamingAudioNextStartTime = 0;
let streamingAudioSources = [];
let streamingAudioObjectUrl = "";

const RECORDING_MIME_CANDIDATES = [
  { mimeType: "audio/webm;codecs=opus", extension: "webm" },
  { mimeType: "audio/webm", extension: "webm" },
  { mimeType: "audio/mp4", extension: "mp4" },
  { mimeType: "audio/ogg;codecs=opus", extension: "ogg" },
];

function pickRecordingMime() {
  if (!window.MediaRecorder || !MediaRecorder.isTypeSupported) {
    return null;
  }
  return RECORDING_MIME_CANDIDATES.find((item) => MediaRecorder.isTypeSupported(item.mimeType)) || null;
}

function extensionForAudioType(type) {
  const mediaType = (type || "").split(";", 1)[0].trim().toLowerCase();
  if (mediaType === "audio/wav" || mediaType === "audio/wave" || mediaType === "audio/x-wav") {
    return "wav";
  }
  if (mediaType === "audio/webm" || mediaType === "video/webm") {
    return "webm";
  }
  if (mediaType === "audio/mp4") {
    return "mp4";
  }
  if (mediaType === "audio/ogg") {
    return "ogg";
  }
  if (mediaType === "audio/mpeg" || mediaType === "audio/mp3") {
    return "mp3";
  }
  if (mediaType === "audio/flac") {
    return "flac";
  }
  return "webm";
}

function setStatus(state, text) {
  statusPill.className = `pill ${state}`;
  statusPill.textContent = text;
}

function resetStreamingAudio() {
  streamingAudioSources.forEach((source) => {
    try {
      source.stop();
    } catch {
      // Already ended or not started yet.
    }
  });
  streamingAudioSources = [];
  streamingAudioNextStartTime = 0;

  if (streamingAudioContext && streamingAudioContext.state !== "closed") {
    streamingAudioContext.close().catch(() => {});
  }
  streamingAudioContext = null;

  if (streamingAudioObjectUrl) {
    URL.revokeObjectURL(streamingAudioObjectUrl);
    streamingAudioObjectUrl = "";
  }
}

function base64ToArrayBuffer(value) {
  const binary = window.atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let idx = 0; idx < binary.length; idx += 1) {
    bytes[idx] = binary.charCodeAt(idx);
  }
  return bytes.buffer;
}

async function ensureStreamingAudioContext() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    throw new Error("Web Audio API is not available in this browser.");
  }
  if (!streamingAudioContext || streamingAudioContext.state === "closed") {
    streamingAudioContext = new AudioContextClass();
    streamingAudioNextStartTime = 0;
  }
  if (streamingAudioContext.state === "suspended") {
    await streamingAudioContext.resume();
  }
  return streamingAudioContext;
}

async function enqueueStreamingAudioChunk(audioB64) {
  const context = await ensureStreamingAudioContext();
  const audioBuffer = await context.decodeAudioData(base64ToArrayBuffer(audioB64));
  const source = context.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(context.destination);

  const startAt = Math.max(streamingAudioNextStartTime, context.currentTime + 0.03);
  source.start(startAt);
  streamingAudioNextStartTime = startAt + audioBuffer.duration;
  streamingAudioSources.push(source);
  source.onended = () => {
    streamingAudioSources = streamingAudioSources.filter((item) => item !== source);
  };

  return {
    audioBuffer,
    duration: audioBuffer.duration,
    queuedUntil: Math.max(0, streamingAudioNextStartTime - context.currentTime),
  };
}

function audioBuffersToWavBlob(buffers) {
  if (!buffers.length) {
    return null;
  }

  const sampleRate = buffers[0].sampleRate;
  const channelCount = Math.max(...buffers.map((buffer) => buffer.numberOfChannels));
  const frameCount = buffers.reduce((total, buffer) => total + buffer.length, 0);
  const bytesPerSample = 2;
  const blockAlign = channelCount * bytesPerSample;
  const dataSize = frameCount * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);
  let offset = 0;

  const writeString = (value) => {
    for (let idx = 0; idx < value.length; idx += 1) {
      view.setUint8(offset, value.charCodeAt(idx));
      offset += 1;
    }
  };

  writeString("RIFF");
  view.setUint32(offset, 36 + dataSize, true);
  offset += 4;
  writeString("WAVE");
  writeString("fmt ");
  view.setUint32(offset, 16, true);
  offset += 4;
  view.setUint16(offset, 1, true);
  offset += 2;
  view.setUint16(offset, channelCount, true);
  offset += 2;
  view.setUint32(offset, sampleRate, true);
  offset += 4;
  view.setUint32(offset, sampleRate * blockAlign, true);
  offset += 4;
  view.setUint16(offset, blockAlign, true);
  offset += 2;
  view.setUint16(offset, 16, true);
  offset += 2;
  writeString("data");
  view.setUint32(offset, dataSize, true);
  offset += 4;

  buffers.forEach((buffer) => {
    for (let frame = 0; frame < buffer.length; frame += 1) {
      for (let channel = 0; channel < channelCount; channel += 1) {
        const sourceChannel = Math.min(channel, buffer.numberOfChannels - 1);
        const sample = Math.max(-1, Math.min(1, buffer.getChannelData(sourceChannel)[frame] || 0));
        view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
        offset += 2;
      }
    }
  });

  return new Blob([arrayBuffer], { type: "audio/wav" });
}

function toWebOutputUrl(outputPath) {
  if (!outputPath) {
    return "";
  }
  const marker = "/outputs/";
  const idx = outputPath.lastIndexOf(marker);
  if (idx >= 0) {
    return outputPath.slice(idx);
  }
  if (outputPath.startsWith("outputs/")) {
    return `/${outputPath}`;
  }
  return outputPath;
}

async function refreshWorkspaces() {
  if (!workspaceOptions) {
    return;
  }
  workspaceOptions.innerHTML = "";
  try {
    const resp = await fetch(`${window.API_PREFIX}/rag/workspaces`);
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Failed to load workspaces");
    }
    if (Array.isArray(data)) {
      validWorkspaceIds = [];
      data.forEach((ws) => {
        const id = ws.workspace_id || ws.id || "";
        if (!id) {
          return;
        }
        validWorkspaceIds.push(id);
        const option = document.createElement("option");
        option.value = id;
        option.label = ws.name ? `${ws.name} (${id})` : id;
        workspaceOptions.appendChild(option);
      });
      if (!workspaceInput.value && data.length > 0) {
        workspaceInput.value = data[0].workspace_id || data[0].id || "";
      }
    }
  } catch (err) {
    validWorkspaceIds = [];
    resultBox.textContent = `Workspace list warning: ${String(err)}`;
  }
}

function resolveWorkspaceId(rawValue) {
  const value = (rawValue || "").trim();
  if (!validWorkspaceIds.length) {
    return value || null;
  }
  if (!value) {
    workspaceInput.value = validWorkspaceIds[0];
    return validWorkspaceIds[0];
  }
  if (validWorkspaceIds.includes(value)) {
    return value;
  }
  workspaceInput.value = validWorkspaceIds[0];
  return validWorkspaceIds[0];
}

if (refreshWorkspacesBtn) {
  refreshWorkspacesBtn.addEventListener("click", () => {
    refreshWorkspaces();
  });
}

function getSelectedAudioFile() {
  const file = audioFileInput?.files?.[0] || null;
  if (file) {
    return file;
  }
  if (recordedBlob) {
    const type = recordedBlob.type || "audio/webm";
    const name = recordedBlobName || `live_record.${extensionForAudioType(type)}`;
    return new File([recordedBlob], name, { type });
  }
  return null;
}

if (audioFileInput) {
  audioFileInput.addEventListener("change", () => {
    const file = audioFileInput.files?.[0];
    if (!file) {
      return;
    }
    recordedBlob = null;
    recordedBlobName = "";
    recordState.textContent = `Using upload: ${file.name}`;
    inputAudio.src = URL.createObjectURL(file);
  });
}

if (recordBtn) {
  recordBtn.addEventListener("click", async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Microphone API not available. Use HTTPS or upload audio file instead.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorderFormat = pickRecordingMime();
      mediaRecorder = recorderFormat
        ? new MediaRecorder(stream, { mimeType: recorderFormat.mimeType })
        : new MediaRecorder(stream);
      recordingChunks = [];
      recordedBlob = null;
      recordedBlobName = "";

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          recordingChunks.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const type = mediaRecorder.mimeType || recorderFormat?.mimeType || "audio/webm";
        recordedBlob = new Blob(recordingChunks, { type });
        recordedBlobName = `live_record.${recorderFormat?.extension || extensionForAudioType(type)}`;
        inputAudio.src = URL.createObjectURL(recordedBlob);
        recordState.textContent = `Recorded ${Math.round(recordedBlob.size / 1024)} KB (${recordedBlobName})`;
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start();
      recordBtn.disabled = true;
      stopBtn.disabled = false;
      recordState.textContent = "Recording...";
    } catch (err) {
      recordState.textContent = `Mic error: ${String(err)}`;
    }
  });
}

if (stopBtn) {
  stopBtn.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    recordBtn.disabled = false;
    stopBtn.disabled = true;
  });
}

if (form) {
  refreshWorkspaces();
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    submitBtn.disabled = true;
    setStatus("running", "running");

    asrText.value = "";
    ragText.value = "";
    asrFilePath.textContent = "N/A";
    ttsFilePath.textContent = "N/A";
    ttsAudio.src = "";
    resetStreamingAudio();

    const audio = getSelectedAudioFile();
    console.log("Selected audio:", audio);
    if (!audio) {
      setStatus("error", "error");
      resultBox.textContent = "Please upload audio or record from microphone first.";
      submitBtn.disabled = false;
      return;
    }

    console.log("Audio file:", audio.name, "size:", audio.size);
    const workspaceId = resolveWorkspaceId(document.getElementById("workspace_id").value);
    const systemPromptId = document.getElementById("system_prompt_id").value || null;
    const voiceId = document.getElementById("voice_id").value || null;

    try {
      const streamForm = new FormData();
      streamForm.append("audio", audio, audio.name || "input_audio.wav");
      streamForm.append("workspace_id", workspaceId || "");
      streamForm.append("system_prompt_id", systemPromptId || "");
      streamForm.append("voice_id", voiceId || "");

      const streamResp = await fetch(`${window.API_PREFIX}/pipeline/stt-rag-tts/stream`, {
        method: "POST",
        body: streamForm,
      });

      console.log("Fetch response status:", streamResp.status);
      console.log("Fetch response headers:", streamResp.headers);
      console.log("Content-Type:", streamResp.headers.get("content-type"));

      if (!streamResp.ok) {
        const errorText = await streamResp.text();
        throw new Error(`Streaming failed: ${errorText}`);
      }

      console.log("Response body reader available:", !!streamResp.body);
      const reader = streamResp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let currentEvent = null;
      let currentDataLines = [];
      let aggregatedData = {
        asr: {},
        rag: { answer: "", segments: [] },
        timings: {},
        tts: { chunks_received: 0, chunks_scheduled: 0, chunks: [] },
      };
      let audioChunks = [];
      let decodedAudioBuffers = [];
      let ragSegmentsById = {};

      const processLine = async (line) => {
        if (line.startsWith("event: ")) {
          currentEvent = line.slice(7).trim();
          currentDataLines = [];
          console.log("SSE event type:", currentEvent);
          return;
        }

        if (line.startsWith("data: ") && currentEvent) {
          currentDataLines.push(line.slice(6).trim());
          return;
        }

        if (!line.trim() && currentEvent) {
          const dataStr = currentDataLines.join("\n").trim();
          const eventName = currentEvent;
          currentEvent = null;
          currentDataLines = [];
          if (!dataStr) {
            return;
          }

          try {
            const data = JSON.parse(dataStr);
            console.log("SSE data for", eventName, ":", data);

            if (eventName === "asr_done") {
              console.log("asr_done event:", data);
              asrText.value = data.transcript || "";
              asrFilePath.textContent = data.transcript_path || "N/A";
              aggregatedData.asr = data;
            } else if (eventName === "rag_delta") {
              ragText.value = data.answer_so_far || "";
              aggregatedData.rag.answer = data.answer_so_far || "";
            } else if (eventName === "rag_segment") {
              const segment = {
                segment_id: data.segment_id,
                text: data.text || "",
                text_len: (data.text || "").length,
              };
              ragSegmentsById[data.segment_id] = segment;
              aggregatedData.rag.segments.push(segment);
            } else if (eventName === "tts_chunk") {
              if (data.audio_b64) {
                audioChunks.push(data.audio_b64);
                aggregatedData.tts.chunks_received = audioChunks.length;
                ttsFilePath.textContent = `[Streaming playback - ${audioChunks.length} chunks received]`;
                const chunkInfo = {
                  segment_id: data.segment_id,
                  chunk_index: data.chunk_index,
                  sample_rate: data.sample_rate,
                  audio_samples: data.audio_samples,
                  audio_duration: data.audio_duration,
                  synth_method: data.synth_method,
                  voice_id: data.voice_id,
                  audio_b64_chars: data.audio_b64.length,
                  text: ragSegmentsById[data.segment_id]?.text || "",
                };
                try {
                  const playback = await enqueueStreamingAudioChunk(data.audio_b64);
                  decodedAudioBuffers.push(playback.audioBuffer);
                  aggregatedData.tts.chunks_scheduled += 1;
                  aggregatedData.tts.last_chunk_duration = playback.duration;
                  aggregatedData.tts.queued_seconds = playback.queuedUntil;
                  chunkInfo.duration = playback.duration;
                  chunkInfo.queued_seconds = playback.queuedUntil;
                  ttsFilePath.textContent = `[Streaming playback - ${audioChunks.length} chunks queued]`;
                } catch (playbackError) {
                  aggregatedData.tts.playback_error = String(playbackError);
                  chunkInfo.playback_error = String(playbackError);
                  console.warn("Streaming audio playback failed:", playbackError);
                }
                aggregatedData.tts.chunks.push(chunkInfo);
              }
            } else if (eventName === "timing") {
              aggregatedData.timings[data.step] = data.ms;
            } else if (eventName === "done") {
              ragText.value = data.answer || "";
              aggregatedData.rag.answer = data.answer || "";
              aggregatedData.timings = data.timings || {};

              if (decodedAudioBuffers.length > 0) {
                const mergedAudio = audioBuffersToWavBlob(decodedAudioBuffers);
                if (mergedAudio) {
                  streamingAudioObjectUrl = URL.createObjectURL(mergedAudio);
                  ttsAudio.src = streamingAudioObjectUrl;
                  aggregatedData.tts.final_audio_seconds = decodedAudioBuffers.reduce(
                    (total, buffer) => total + buffer.duration,
                    0,
                  );
                  aggregatedData.tts.final_audio_bytes = mergedAudio.size;
                }
                ttsFilePath.textContent = `[Streaming playback - ${audioChunks.length} chunks total, replay ready]`;
              } else if (audioChunks.length > 0) {
                ttsFilePath.textContent = `[Streaming playback - ${audioChunks.length} chunks total, no replay audio]`;
              }
            } else if (eventName === "error") {
              throw new Error(`${data.stage || "unknown"}: ${data.message}`);
            }
          } catch (e) {
            if (eventName === "error") {
              throw e;
            }
            console.warn("Skipping malformed SSE event:", eventName, dataStr, e);
          }
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          await processLine(line);
        }
      }

      setStatus("done", "done");
      resultBox.textContent = JSON.stringify(aggregatedData, null, 2);
    } catch (err) {
      setStatus("error", "error");
      resultBox.textContent = String(err);
    } finally {
      submitBtn.disabled = false;
    }
  });
}
