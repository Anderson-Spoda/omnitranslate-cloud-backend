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

# 以 (text, summary_mode) 為 key 的簡單記憶體快取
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
      <title>OmniTranslate 雙代理翻譯測試台</title>
      <style>
        body { font-family: sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; }
        textarea { width: 100%; height: 110px; font-size: 16px; padding: 10px; box-sizing: border-box; }
        button { margin-top: 12px; padding: 10px 20px; font-size: 16px; cursor: pointer; }
        pre { background: #f4f4f4; padding: 14px; white-space: pre-wrap; border-radius: 6px; }
      </style>
    </head>
    <body>
      <h2>OmniTranslate 雙代理翻譯後端測試</h2>
      <label><input type="checkbox" id="summaryMode" /> 摘要模式</label><br/>
      <textarea id="inputText" placeholder="輸入要翻譯的文字..."></textarea><br/>
      <button onclick="sendTranslate()">送出翻譯</button>
      <h3>翻譯結果</h3>
      <pre id="resultBox">尚未送出請求</pre>
      <script>
        async function sendTranslate() {
          const text = document.getElementById("inputText").value;
          const summary_mode = document.getElementById("summaryMode").checked;
          const box = document.getElementById("resultBox");
          box.textContent = "處理中，請稍候...";
          try {
            const res = await fetch("/translate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text, summary_mode })
            });
            const data = await res.json();
            box.textContent = JSON.stringify(data, null, 2);
          } catch (err) {
            box.textContent = "發生錯誤：" + err;
          }
        }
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
        # 只有成功取得非原文結果時才寫入快取，避免把降級原文快取起來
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