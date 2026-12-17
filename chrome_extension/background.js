let activeTabId = null;

async function ensureOffscreenDocument() {
  const offscreenUrl = chrome.runtime.getURL("offscreen.html");
  const existingContexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [offscreenUrl],
  });
  if (existingContexts.length > 0) return;

  await chrome.offscreen.createDocument({
    url: "offscreen.html",
    reasons: ["USER_MEDIA"],
    justification: "Capture active tab audio and send chunks to OmniTranslate backend.",
  });
}

async function injectSubtitleOverlay(tabId, nativeLang) {
  await chrome.scripting.executeScript({
    target: { tabId },
    func: (lang) => {
      const existing = document.getElementById("omnit-floating-box");
      if (existing) existing.remove();

      let collapsed = false;

      const box = document.createElement("div");
      box.id = "omnit-floating-box";
      box.style.cssText = [
        "position:fixed",
        "right:24px",
        "bottom:24px",
        "width:360px",
        "background:rgba(17,24,39,0.92)",
        "color:#ffffff",
        "border-radius:10px",
        "box-shadow:0 8px 24px rgba(0,0,0,0.35)",
        "z-index:2147483647",
        "font-family:sans-serif",
        "overflow:hidden",
      ].join(";");

      const header = document.createElement("div");
      header.style.cssText = "background:rgba(31,41,55,0.96);padding:8px 12px;font-size:12px;cursor:move;user-select:none;display:flex;justify-content:space-between;align-items:center;";

      const titleSpan = document.createElement("span");
      titleSpan.textContent = `OmniTranslate 即時字幕｜母語：${lang}`;

      const collapseBtn = document.createElement("button");
      collapseBtn.id = "omnit-collapse-btn";
      collapseBtn.textContent = "收納";
      collapseBtn.style.cssText = "font-size:11px;padding:2px 8px;cursor:pointer;border-radius:4px;border:none;background:#374151;color:#f9fafb;";

      const body = document.createElement("div");
      body.id = "omnit-sub-body";
      body.style.cssText = "padding:12px;font-size:15px;line-height:1.5;";

      const src = document.createElement("div");
      src.id = "omnit-sub-src";
      src.textContent = "原文：聆聽分頁音訊中...";
      src.style.cssText = "font-size:12px;color:#cbd5e1;margin-bottom:6px;";

      const out = document.createElement("div");
      out.id = "omnit-sub-out";
      out.textContent = "譯文：等待語音片段...";

      collapseBtn.addEventListener("click", () => {
        collapsed = !collapsed;
        body.style.display = collapsed ? "none" : "block";
        collapseBtn.textContent = collapsed ? "展開" : "收納";
      });

      header.appendChild(titleSpan);
      header.appendChild(collapseBtn);
      body.appendChild(src);
      body.appendChild(out);
      box.appendChild(header);
      box.appendChild(body);
      document.body.appendChild(box);

      let dragging = false, ox = 0, oy = 0;
      header.addEventListener("mousedown", (e) => {
        if (e.target === collapseBtn) return;
        dragging = true;
        const r = box.getBoundingClientRect();
        ox = e.clientX - r.left;
        oy = e.clientY - r.top;
        box.style.right = "auto";
        box.style.bottom = "auto";
        box.style.left = r.left + "px";
        box.style.top = r.top + "px";
      });
      document.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        box.style.left = (e.clientX - ox) + "px";
        box.style.top = (e.clientY - oy) + "px";
      });
      document.addEventListener("mouseup", () => { dragging = false; });
    },
    args: [nativeLang],
  });
}

async function updateSubtitleOnTab(tabId, payload) {
  if (!tabId) return;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      func: (data) => {
        const srcEl = document.getElementById("omnit-sub-src");
        const outEl = document.getElementById("omnit-sub-out");
        if (!srcEl || !outEl) return;
        srcEl.textContent = "原文：" + (data.transcript || "—");
        if (data.skipped) {
          outEl.textContent = "（純音樂 / 無效片段，已休眠略過）";
        } else if (data.same_language) {
          outEl.textContent = "（偵測為母語，已略過翻譯）";
        } else {
          outEl.textContent = data.output || data.warning || "（無輸出）";
        }
      },
      args: [payload],
    });
  } catch {}
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === "START_CAPTURE") {
    (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) {
        sendResponse({ message: "找不到目前作用中的分頁。" });
        return;
      }

      const nativeLang = msg.settings?.nativeLang || "繁體中文";
      activeTabId = tab.id;
      await ensureOffscreenDocument();
      await injectSubtitleOverlay(tab.id, nativeLang);

      chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }, (streamId) => {
        if (chrome.runtime.lastError || !streamId) {
          sendResponse({ message: "無法取得分頁音訊：" + (chrome.runtime.lastError?.message || "未知錯誤") });
          return;
        }
        chrome.runtime.sendMessage({
          type: "OFFSCREEN_START",
          streamId,
          settings: msg.settings,
        });
        sendResponse({ message: `已開始擷取分頁 #${tab.id} 聲音（母語：${nativeLang}）` });
      });
    })();
    return true;
  }

  if (msg.type === "STOP_CAPTURE") {
    chrome.runtime.sendMessage({ type: "OFFSCREEN_STOP" });
    sendResponse({ message: "已停止分頁音訊擷取。" });
    return true;
  }

  if (msg.type === "SUBTITLE_RESULT") {
    updateSubtitleOnTab(activeTabId, msg.data);
  }
});