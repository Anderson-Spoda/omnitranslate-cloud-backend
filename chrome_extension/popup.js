const DEFAULT_BACKEND_URL = "https://omnitranslate-cloud-backend.onrender.com";

const nativeLangSelect = document.getElementById("nativeLang");
const intervalSelect = document.getElementById("intervalSec");
const summaryCheckbox = document.getElementById("summaryMode");
const statusDiv = document.getElementById("status");

chrome.storage.local.get(["nativeLang", "intervalSec", "summaryMode"], (data) => {
  if (data.nativeLang) nativeLangSelect.value = data.nativeLang;
  if (data.intervalSec) intervalSelect.value = String(data.intervalSec);
  if (typeof data.summaryMode === "boolean") summaryCheckbox.checked = data.summaryMode;
});

function saveSettings() {
  const settings = {
    backendUrl: DEFAULT_BACKEND_URL,
    nativeLang: nativeLangSelect.value || "繁體中文",
    intervalSec: Number(intervalSelect.value) || 5,
    summaryMode: summaryCheckbox.checked,
  };
  chrome.storage.local.set(settings);
  return settings;
}

nativeLangSelect.addEventListener("change", saveSettings);
intervalSelect.addEventListener("change", saveSettings);
summaryCheckbox.addEventListener("change", saveSettings);

document.getElementById("startBtn").addEventListener("click", () => {
  const settings = saveSettings();
  statusDiv.textContent = `正在啟動（母語：${settings.nativeLang}）...`;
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