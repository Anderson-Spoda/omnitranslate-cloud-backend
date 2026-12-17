import base64
import os
import time
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.genai import types
from pydantic import BaseModel
from test_stage1_dual_agent import DualAgentCoreTester, MODEL_ID, client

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
cache: dict[tuple[str, bool], dict] = {}

MAX_RETRIES = 2
BASE_BACKOFF_SECONDS = 2.0


class TranslateRequest(BaseModel):
    text: str
    summary_mode: bool = False


class AudioTranslateRequest(BaseModel):
    audio_base64: str
    mime_type: str = "audio/webm"
    summary_mode: bool = False


def is_rate_limit_error(err: Exception) -> bool:
    msg = str(err).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


def run_with_retry(text: str, summary_mode: bool) -> dict:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return agent.run_turn_with_trace(
                text,
                summary_mode=summary_mode,
                enable_search=False,
            )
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


def translate_with_cache(text: str, summary_mode: bool, prefix_trace: list[str] | None = None) -> dict:
    base_trace = prefix_trace or []
    cache_key = (text, summary_mode)

    if cache_key in cache:
        cached_entry = cache[cache_key]
        return {
            "output": cached_entry["output"],
            "skipped": cached_entry["skipped"],
            "summary_mode": summary_mode,
            "cached": True,
            "trace": base_trace + cached_entry["trace"] + ["[Cache] 命中記憶體快取。"],
        }

    try:
        result = run_with_retry(text, summary_mode)
        out = result["output"]
        skipped = bool(result["skipped"])
        agent_trace = result.get("trace", [])

        if skipped or (out and out != text):
            cache[cache_key] = {
                "output": out,
                "skipped": skipped,
                "trace": agent_trace,
            }

        return {
            "output": out if not skipped else "",
            "skipped": skipped,
            "summary_mode": summary_mode,
            "cached": False,
            "trace": base_trace + agent_trace,
        }
    except Exception as e:
        if is_rate_limit_error(e):
            return {
                "output": text,
                "skipped": False,
                "summary_mode": summary_mode,
                "cached": False,
                "warning": "429 配額限制，已重試仍達上限，暫回傳原文",
                "trace": base_trace + ["[Quota Warning] 遇到 429 配額限制，已重試仍達上限，暫回傳原文。"],
            }
        raise HTTPException(status_code=500, detail=str(e))


def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str) -> str:
    prompt = (
        "請聽這段影片音訊並轉錄出語音內容（保留原語言文字，不要翻譯）。"
        "若整段是純音樂、環境音、笑聲、掌聲或幾乎無聲，請只回覆 [音樂]。"
        "若聽不清楚或無有效語音，請只回覆 [無效]。"
        "只輸出轉錄文字本身，不要加任何說明或標點前綴。"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (response.text or "").strip()


@app.get("/")
def root():
    return {"service": "OmniTranslate Cloud Dual-Agent API", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/translate")
def translate(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text 不可為空")
    data = translate_with_cache(text, req.summary_mode)
    return {"input": text, **data}


@app.post("/transcribe-translate")
def transcribe_and_translate(req: AudioTranslateRequest):
    try:
        audio_bytes = base64.b64decode(req.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="audio_base64 格式無效")

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="音訊內容不可為空")

    try:
        stt_text = transcribe_audio_bytes(audio_bytes, req.mime_type)
    except Exception as e:
        if is_rate_limit_error(e):
            return {
                "transcript": "",
                "output": "",
                "skipped": False,
                "summary_mode": req.summary_mode,
                "cached": False,
                "warning": "429 配額限制，語音轉錄暫時達上限",
                "trace": ["[Quota Warning] 語音轉錄遇到 429 配額限制。"],
            }
        raise HTTPException(status_code=500, detail=f"語音轉錄失敗：{e}")

    if not stt_text or stt_text in ("[音樂]", "[無效]"):
        return {
            "transcript": stt_text or "[無效]",
            "output": "",
            "skipped": True,
            "summary_mode": req.summary_mode,
            "cached": False,
            "trace": [f"[音訊感知] 辨識結果為「{stt_text or '[無效]'}」→ 自動休眠略過雙代理翻譯。"],
        }

    data = translate_with_cache(
        stt_text,
        req.summary_mode,
        prefix_trace=[f"[STT 轉錄] {stt_text}"],
    )
    return {"transcript": stt_text, **data}