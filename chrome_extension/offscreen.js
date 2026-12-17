let mediaStream = null;
let audioCtx = null;
let recordTimer = null;
let currentSettings = null;

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = String(reader.result || "");
      const idx = result.indexOf(",");
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function sendChunkToBackend(blob) {
  if (!currentSettings?.backendUrl || blob.size < 1000) return;
  const base64Audio = await blobToBase64(blob);
  const res = await fetch(`${currentSettings.backendUrl}/transcribe-translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      audio_base64: base64Audio,
      mime_type: blob.type || "audio/webm",
      native_lang: currentSettings.nativeLang || "繁體中文",
      summary_mode: Boolean(currentSettings.summaryMode),
    }),
  });
  const data = await res.json();
  chrome.runtime.sendMessage({ type: "SUBTITLE_RESULT", data });
}

function startRecordingLoop(stream, intervalSec) {
  const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
    ? "audio/webm;codecs=opus"
    : "audio/webm";

  const recordOnce = () => {
    if (!stream.active) return;
    const recorder = new MediaRecorder(stream, { mimeType });
    const chunks = [];
    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = async () => {
      const blob = new Blob(chunks, { type: mimeType });
      try {
        await sendChunkToBackend(blob);
      } catch (err) {
        chrome.runtime.sendMessage({
          type: "SUBTITLE_RESULT",
          data: { transcript: "網路錯誤", output: String(err), skipped: false },
        });
      }
    };
    recorder.start();
    setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, intervalSec * 1000);
  };

  recordOnce();
  recordTimer = setInterval(recordOnce, intervalSec * 1000);
}

async function startCapture(streamId, settings) {
  stopCapture();
  currentSettings = settings;

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "tab",
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  audioCtx = new AudioContext();
  const source = audioCtx.createMediaStreamSource(mediaStream);
  source.connect(audioCtx.destination);

  startRecordingLoop(mediaStream, settings.intervalSec || 5);
}

function stopCapture() {
  if (recordTimer) {
    clearInterval(recordTimer);
    recordTimer = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "OFFSCREEN_START") {
    startCapture(msg.streamId, msg.settings).catch((err) => {
      chrome.runtime.sendMessage({
        type: "SUBTITLE_RESULT",
        data: { transcript: "擷取錯誤", output: String(err), skipped: false },
      });
    });
  } else if (msg.type === "OFFSCREEN_STOP") {
    stopCapture();
  }
});