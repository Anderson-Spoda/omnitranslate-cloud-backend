const DEFAULT_BACKEND_URL = "https://omnitranslate-cloud-backend.onrender.com";

const intervalSelect = document.getElementById("intervalSec");
const summaryCheckbox = document.getElementById("summaryMode");
const mutedListDiv = document.getElementById("mutedList");
const statusDiv = document.getElementById("status");

function renderMutedList(list) {
  mutedListDiv.textContent = list && list.length ? "已靜默：" + list.join(", ") : "目前無靜默影片";
}

chrome.storage.local.get(["intervalSec", "summaryMode", "mutedVideos"], (data) => {
  if (data.intervalSec) intervalSelect.value = String(data.intervalSec);
  if (typeof data.summaryMode === "boolean") summaryCheckbox.checked = data.summaryMode;
  renderMutedList(data.mutedVideos || []);
});

function saveSettings() {
  const settings = {
    backendUrl: DEFAULT_BACKEND_URL,
    intervalSec: Number(intervalSelect.value) || 5,
    summaryMode: summaryCheckbox.checked,
  };
  chrome.storage.local.set(settings);
  return settings;
}

document.getElementById("clearMutedBtn").addEventListener("click", () => {
  chrome.storage.local.set({ mutedVideos: [] }, () => {
    renderMutedList([]);
    statusDiv.textContent = "已清除靜默影片清單。";
  });
});

document.getElementById("startBtn").addEventListener("click", () => {
  const settings = saveSettings();
  statusDiv.textContent = "正在啟動分頁音訊與字幕...";
  chrome.runtime.sendMessage({ type: "START_CAPTURE", settings }, (resp) => {
    if (chrome.runtime.lastError) {
      statusDiv.textContent = "啟動失敗：" + chrome.runtime.lastError.message;
      return;
    }
    statusDiv.textContent = resp?.message || "已開始運作";
  });
});

document.getElementById("stopBtn").addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "STOP_CAPTURE" }, (resp) => {
    statusDiv.textContent = resp?.message || "已停止運作";
  });
});