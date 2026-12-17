import os
import time
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from test_stage1_dual_agent import DualAgentCoreTester

app = FastAPI(title="OmniTranslate Cloud Dual-Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("缺少環境變數 GEMINI_API_KEY")

agent = DualAgentCoreTester(target_lang="繁體中文", latency_threshold=1.5)
cache: dict[tuple[str, bool], str] = {}

MAX_RETRIES = 2
BASE_BACKOFF_SECONDS = 2.0


class TranslateRequest(BaseModel):
    text: str
    summary_mode: bool = False


def is_rate_limit_error(err: Exception) -> bool:
    msg = str(err).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


def run_with_retry(text: str, summary_mode: bool) -> str:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            res = agent.run_turn(text, summary_mode=summary_mode)
            return str(res).strip() if res is not None else ""
        except Exception as e:
            last_err = e
            print(
                f"[Gemini Error] attempt={attempt + 1}/{MAX_RETRIES + 1} "
                f"text={text!r} summary_mode={summary_mode} err={repr(e)}",
                flush=True,
            )
            if is_rate_limit_error(e) and attempt < MAX_RETRIES:
                sleep_sec = BASE_BACKOFF_SECONDS * (2 ** attempt)
                print(f"[Retry Backoff] 遇到 429，等待 {sleep_sec:.1f} 秒後重試...", flush=True)
                time.sleep(sleep_sec)
                continue
            break

    traceback.print_exc()
    assert last_err is not None
    raise last_err


@app.get("/", response_class=HTMLResponse)
def chinese_ui():
    return """
    <!DOCTYPE html>
    <html lang="zh-Hant">
    <head>
      <meta charset="UTF-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      <title>OmniTranslate 雙代理互動與翻譯測試台</title>
      <style>
        body { font-family: sans-serif; max-width: 860px; margin: 28px auto; padding: 0 16px; color: #222; }
        .panel { border: 1px solid #ddd; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; background: #fafafa; }
        .panel h3 { margin: 0 0 10px 0; font-size: 16px; }
        .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; }
        label { font-size: 14px; }
        select, input[type="text"], input[type="range"] { padding: 6px 8px; font-size: 14px; }
        textarea { width: 100%; height: 96px; font-size: 15px; padding: 10px; box-sizing: border-box; border-radius: 6px; border: 1px solid #bbb; }
        button { padding: 8px 14px; font-size: 14px; cursor: pointer; border-radius: 6px; border: 1px solid #888; background: #fff; }
        button.primary { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
        pre { background: #f3f4f6; padding: 12px; white-space: pre-wrap; border-radius: 6px; font-size: 13px; }
        .prompt-banner { border: 1px solid #f59e0b; background: #fffbeb; padding: 12px 14px; border-radius: 8px; margin-bottom: 16px; display: none; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #e5e7eb; margin-right: 6px; }
        #floatingSubtitle {
          position: fixed;
          right: 24px;
          bottom: 24px;
          width: 340px;
          background: rgba(17, 24, 39, 0.9);
          color: #ffffff;
          border-radius: 10px;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
          z-index: 9999;
          overflow: hidden;
        }
        #floatingHeader {
          background: rgba(31, 41, 55, 0.95);
          padding: 8px 12px;
          font-size: 13px;
          cursor: move;
          user-select: none;
          display: flex;
          justify-content: space-between;
          align-items: center;
        }
        #floatingBody { padding: 12px; font-size: 15px; line-height: 1.5; }
        .sub-source { font-size: 12px; color: #cbd5e1; margin-bottom: 6px; }
        .sub-status { font-size: 12px; color: #93c5fd; margin-top: 8px; }
      </style>
    </head>
    <body>
      <h2>OmniTranslate 雙代理工作流程與翻譯測試台</h2>

      <div class="panel">
        <h3>步驟一：偏好初始化（使用者設定）</h3>
        <div class="row">
          <label>預設母語：
            <select id="prefLang">
              <option value="繁體中文" selected>繁體中文</option>
              <option value="English">English</option>
              <option value="日本語">日本語</option>
            </select>
          </label>
          <label>翻譯風格：
            <select id="prefStyle">
              <option value="口語自然" selected>口語自然</option>
              <option value="專業精準">專業精準</option>
            </select>
          </label>
          <label><input type="checkbox" id="summaryMode" /> 摘要模式（延遲超過 1.5s 可切至核心摘要）</label>
        </div>
        <div class="row">
          <label>懸浮框透明度：
            <input type="range" id="prefOpacity" min="0.4" max="1" step="0.05" value="0.9" oninput="applyPrefs()" />
            <span id="opacityVal">90%</span>
          </label>
          <label>字體大小：
            <select id="prefFontSize" onchange="applyPrefs()">
              <option value="14px">小 (14px)</option>
              <option value="16px" selected>中 (16px)</option>
              <option value="19px">大 (19px)</option>
            </select>
          </label>
          <button onclick="savePrefs()">儲存偏好</button>
          <span id="prefStatus" class="badge">尚未儲存</span>
        </div>
      </div>

      <div class="panel">
        <h3>步驟二：非母語影片偵測、主動詢問與靜默記憶</h3>
        <div class="row">
          <label>目前影片 ID：
            <input type="text" id="videoIdInput" value="kr_tech_review_01" />
          </label>
          <button onclick="simulateVideoDetected()">模擬偵測到非母語影片</button>
          <button onclick="clearMutedVideos()">清除靜默記憶清單</button>
        </div>
        <div id="mutedListBox" style="font-size: 13px; color: #4b5563;">靜默記憶（本片不打擾）：無</div>
      </div>

      <div id="videoPromptBanner" class="prompt-banner">
        <strong>偵測到非母語影片（<span id="promptVideoId"></span>）：</strong>
        是否開啟雙代理即時字幕與翻譯？
        <button class="primary" onclick="acceptVideoPrompt()">開啟翻譯</button>
        <button onclick="dismissVideoPrompt()">不需要（靜默記憶本片）</button>
      </div>

      <div class="panel">
        <h3>步驟三：輸入片段與雙代理協作流程（Translator → Supervisor → 懸浮字幕）</h3>
        <textarea id="inputText" placeholder="輸入語音辨識片段或測試文字（例如：이터널 리턴）..."></textarea>
        <div class="row" style="margin-top: 10px;">
          <button class="primary" onclick="sendTranslate()">送出翻譯並走雙代理審核</button>
          <button onclick="toggleFloating()">顯示／隱藏懸浮字幕框</button>
        </div>

        <div id="agentTraceBox" style="margin-top: 12px; font-size: 13px;">
          <span class="badge">1. Translator 初稿</span>
          <span class="badge">2. Supervisor 審核</span>
          <span class="badge">3. 懸浮字幕渲染</span>
          <div id="agentTraceDetail" style="margin-top: 6px; color: #374151;">尚未執行雙代理流程。</div>
        </div>

        <h4 style="margin: 12px 0 6px 0;">後端原始 JSON 回應</h4>
        <pre id="resultBox">尚未送出請求</pre>
      </div>

      <div id="floatingSubtitle">
        <div id="floatingHeader">
          <span>雙代理懸浮字幕框（可拖曳）</span>
          <button style="padding: 2px 6px; font-size: 11px;" onclick="toggleFloating()">✕</button>
        </div>
        <div id="floatingBody">
          <div id="subSource" class="sub-source">原文片段：—</div>
          <div id="subTarget">等待翻譯字幕上屏...</div>
          <div id="subStatus" class="sub-status">狀態：待命</div>
        </div>
      </div>

      <script>
        const STORAGE_PREFS = "omnitranslate_prefs_v1";
        const STORAGE_MUTED = "omnitranslate_muted_videos_v1";
        let subtitleEnabled = true;

        function getMutedVideos() {
          try {
            return JSON.parse(localStorage.getItem(STORAGE_MUTED) || "[]");
          } catch {
            return [];
          }
        }

        function setMutedVideos(list) {
          localStorage.setItem(STORAGE_MUTED, JSON.stringify(list));
          renderMutedVideos();
        }

        function renderMutedVideos() {
          const muted = getMutedVideos();
          const box = document.getElementById("mutedListBox");
          box.textContent = "靜默記憶（本片不打擾）：" + (muted.length ? muted.join(", ") : "無");
        }

        function clearMutedVideos() {
          setMutedVideos([]);
        }

        function simulateVideoDetected() {
          const vid = document.getElementById("videoIdInput").value.trim() || "video_default";
          const muted = getMutedVideos();
          if (muted.includes(vid)) {
            document.getElementById("videoPromptBanner").style.display = "none";
            document.getElementById("subStatus").textContent = `影片 ${vid} 已在靜默記憶中，不主動彈出提示。`;
            return;
          }
          document.getElementById("promptVideoId").textContent = vid;
          document.getElementById("videoPromptBanner").style.display = "block";
        }

        function acceptVideoPrompt() {
          const vid = document.getElementById("promptVideoId").textContent;
          subtitleEnabled = true;
          document.getElementById("floatingSubtitle").style.display = "block";
          document.getElementById("videoPromptBanner").style.display = "none";
          document.getElementById("subStatus").textContent = `已為影片 ${vid} 開啟雙代理字幕。`;
        }

        function dismissVideoPrompt() {
          const vid = document.getElementById("promptVideoId").textContent;
          const muted = getMutedVideos();
          if (vid && !muted.includes(vid)) {
            muted.push(vid);
            setMutedVideos(muted);
          }
          document.getElementById("videoPromptBanner").style.display = "none";
          document.getElementById("subStatus").textContent = `已將 ${vid} 寫入長期靜默記憶，本片不再打擾。`;
        }

        function applyPrefs() {
          const op = parseFloat(document.getElementById("prefOpacity").value);
          const fs = document.getElementById("prefFontSize").value;
          document.getElementById("opacityVal").textContent = Math.round(op * 100) + "%";
          const box = document.getElementById("floatingSubtitle");
          box.style.background = `rgba(17, 24, 39, ${op})`;
          document.getElementById("subTarget").style.fontSize = fs;
        }

        function savePrefs() {
          const prefs = {
            lang: document.getElementById("prefLang").value,
            style: document.getElementById("prefStyle").value,
            summary_mode: document.getElementById("summaryMode").checked,
            opacity: document.getElementById("prefOpacity").value,
            fontSize: document.getElementById("prefFontSize").value,
          };
          localStorage.setItem(STORAGE_PREFS, JSON.stringify(prefs));
          applyPrefs();
          document.getElementById("prefStatus").textContent =
            `已儲存（${prefs.lang} / ${prefs.style}）`;
        }

        function loadPrefs() {
          renderMutedVideos();
          try {
            const raw = localStorage.getItem(STORAGE_PREFS);
            if (!raw) {
              applyPrefs();
              return;
            }
            const prefs = JSON.parse(raw);
            if (prefs.lang) document.getElementById("prefLang").value = prefs.lang;
            if (prefs.style) document.getElementById("prefStyle").value = prefs.style;
            if (typeof prefs.summary_mode === "boolean") {
              document.getElementById("summaryMode").checked = prefs.summary_mode;
            }
            if (prefs.opacity) document.getElementById("prefOpacity").value = prefs.opacity;
            if (prefs.fontSize) document.getElementById("prefFontSize").value = prefs.fontSize;
            document.getElementById("prefStatus").textContent =
              `已載入（${document.getElementById("prefLang").value} / ${document.getElementById("prefStyle").value}）`;
          } catch {}
          applyPrefs();
        }

        function toggleFloating() {
          const box = document.getElementById("floatingSubtitle");
          const isHidden = box.style.display === "none";
          box.style.display = isHidden ? "block" : "none";
          subtitleEnabled = isHidden;
        }

        (function initDrag() {
          const box = document.getElementById("floatingSubtitle");
          const header = document.getElementById("floatingHeader");
          let dragging = false, offsetX = 0, offsetY = 0;

          header.addEventListener("mousedown", (e) => {
            dragging = true;
            const rect = box.getBoundingClientRect();
            offsetX = e.clientX - rect.left;
            offsetY = e.clientY - rect.top;
            box.style.right = "auto";
            box.style.bottom = "auto";
            box.style.left = rect.left + "px";
            box.style.top = rect.top + "px";
          });

          document.addEventListener("mousemove", (e) => {
            if (!dragging) return;
            box.style.left = (e.clientX - offsetX) + "px";
            box.style.top = (e.clientY - offsetY) + "px";
          });

          document.addEventListener("mouseup", () => {
            dragging = false;
          });
        })();

        async function sendTranslate() {
          const text = document.getElementById("inputText").value;
          const summary_mode = document.getElementById("summaryMode").checked;
          const style = document.getElementById("prefStyle").value;
          const box = document.getElementById("resultBox");
          const trace = document.getElementById("agentTraceDetail");
          const startTime = performance.now();

          box.textContent = "處理中，請稍候...";
          trace.textContent = `Translator 產出初稿中（風格：${style}，摘要模式：${summary_mode ? "開啟" : "關閉"}）...`;
          document.getElementById("subSource").textContent = "原文片段：" + (text || "—");
          document.getElementById("subStatus").textContent = "狀態：Translator 處理中 → Supervisor 準備審核";

          try {
            const res = await fetch("/translate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text, summary_mode })
            });
            const data = await res.json();
            const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(2);
            box.textContent = JSON.stringify(data, null, 2);

            const outText = data.output ?? data.detail ?? "";
            const latencyNote = parseFloat(elapsedSec) > 1.5 ? "（延遲 > 1.5s，建議切換摘要模式）" : "（延遲 <= 1.5s）";
            const criticMsg = data.warning
              ? `Supervisor 偵測到配額警示（${data.warning}），已安全回傳原文覆寫。`
              : `Supervisor 審核通過（耗時 ${elapsedSec}s ${latencyNote}），已渲染至懸浮字幕框。`;

            trace.textContent = `Translator 初稿完成 → ${criticMsg}`;
            if (subtitleEnabled) {
              document.getElementById("floatingSubtitle").style.display = "block";
              document.getElementById("subTarget").textContent = outText || "（無輸出）";
              document.getElementById("subStatus").textContent =
                `狀態：${data.cached ? "快取命中" : "即時渲染"} | 風格：${style} | ${elapsedSec}s`;
            }
          } catch (err) {
            box.textContent = "發生錯誤：" + err;
            trace.textContent = "雙代理流程中斷：" + err;
            document.getElementById("subStatus").textContent = "狀態：發生錯誤";
          }
        }

        loadPrefs();
      </script>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/translate")
def translate(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text 不可為空")

    cache_key = (text, req.summary_mode)
    if cache_key in cache:
        return {
            "input": text,
            "output": cache[cache_key],
            "summary_mode": req.summary_mode,
            "cached": True,
        }

    try:
        out = run_with_retry(text, req.summary_mode)
        if not out:
            out = text
        if out != text:
            cache[cache_key] = out
        return {
            "input": text,
            "output": out,
            "summary_mode": req.summary_mode,
            "cached": False,
        }
    except Exception as e:
        if is_rate_limit_error(e):
            return {
                "input": text,
                "output": text,
                "summary_mode": req.summary_mode,
                "cached": False,
                "warning": "429 配額限制，已重試仍達上限，暫回傳原文",
            }
        raise HTTPException(status_code=500, detail=str(e))