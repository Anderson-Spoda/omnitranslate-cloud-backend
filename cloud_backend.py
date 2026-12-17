import base64
import json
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
cache: dict[tuple[str, str, bool], dict] = {}

MAX_RETRIES = 2
BASE_BACKOFF_SECONDS = 2.0


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "繁體中文"
    summary_mode: bool = False


class AudioTranslateRequest(BaseModel):
    audio_base64: str
    mime_type: str = "audio/webm"
    native_lang: str = "繁體中文"
    summary_mode: bool = False


def is_rate_limit_error(err: Exception) -> bool:
    msg = str(err).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


def run_with_retry(text: str, target_lang: str, summary_mode: bool) -> dict:
    last_err: Exception | None = None
    agent.target_lang = target_lang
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
                f"text={text!r} target_lang={target_lang!r} summary_mode={summary_mode} err={repr(e)}",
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


def translate_with_cache(
    text: str,
    target_lang: str,
    summary_mode: bool,
    prefix_trace: list[str] | None = None,
) -> dict:
    base_trace = prefix_trace or []
    cache_key = (text, target_lang, summary_mode)

    if cache_key in cache:
        cached_entry = cache[cache_key]
        return {
            "output": cached_entry["output"],
            "skipped": cached_entry["skipped"],
            "same_language": False,
            "summary_mode": summary_mode,
            "cached": True,
            "trace": base_trace + cached_entry["trace"] + ["[Cache] 命中記憶體快取。"],
        }

    try:
        result = run_with_retry(text, target_lang, summary_mode)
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
            "same_language": False,
            "summary_mode": summary_mode,
            "cached": False,
            "trace": base_trace + agent_trace,
        }
    except Exception as e:
        if is_rate_limit_error(e):
            return {
                "output": text,
                "skipped": False,
                "same_language": False,
                "summary_mode": summary_mode,
                "cached": False,
                "warning": "429 配額限制，已重試仍達上限，暫回傳原文",
                "trace": base_trace + ["[Quota Warning] 遇到 429 配額限制，已重試仍達上限，暫回傳原文。"],
            }
        raise HTTPException(status_code=500, detail=str(e))


def transcribe_and_detect_lang(audio_bytes: bytes, mime_type: str, native_lang: str) -> dict:
    prompt = f"""
請聽這段影片音訊並轉錄語音內容（保留原語言文字，不要翻譯），同時判斷語音是否已經是使用者指定的母語「{native_lang}」。
- 若整段是純音樂、環境音、笑聲、掌聲或幾乎無聲：transcript 填 "[音樂]"，is_native_language 填 false。
- 若聽不清楚或無有效語音：transcript 填 "[無效]"，is_native_language 填 false。
- 若有清楚語音，請判斷主要語言是否為「{native_lang}」（例如繁體中文對應台灣/香港繁體中文口語或書面語，English 對應英文，日本語對應日文，한국어 對應韓文）。

請嚴格以 JSON 輸出：
{{
  "transcript": "轉錄原文或 [音樂] 或 [無效]",
  "detected_lang": "偵測到的語言名稱",
  "is_native_language": false
}}
"""
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    data = json.loads(response.text or "{}")
    return {
        "transcript": str(data.get("transcript") or "").strip(),
        "detected_lang": str(data.get("detected_lang") or "").strip(),
        "is_native_language": bool(data.get("is_native_language", False)),
    }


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
    data = translate_with_cache(text, req.target_lang, req.summary_mode)
    return {"input": text, **data}


@app.post("/transcribe-translate")
def transcribe_and_translate(req: AudioTranslateRequest):
    try:
        audio_bytes = base64.b64decode(req.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="audio_base64 格式無效")

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="音訊內容不可為空")

    native_lang = req.native_lang.strip() or "繁體中文"

    try:
        stt = transcribe_and_detect_lang(audio_bytes, req.mime_type, native_lang)
    except Exception as e:
        if is_rate_limit_error(e):
            return {
                "transcript": "",
                "output": "",
                "skipped": False,
                "same_language": False,
                "summary_mode": req.summary_mode,
                "cached": False,
                "warning": "429 配額限制，語音轉錄暫時達上限",
                "trace": ["[Quota Warning] 語音轉錄遇到 429 配額限制。"],
            }
        raise HTTPException(status_code=500, detail=f"語音轉錄失敗：{e}")

    stt_text = stt["transcript"]
    detected_lang = stt["detected_lang"]
    is_native = stt["is_native_language"]

    if not stt_text or stt_text in ("[音樂]", "[無效]"):
        return {
            "transcript": stt_text or "[無效]",
            "output": "",
            "skipped": True,
            "same_language": False,
            "summary_mode": req.summary_mode,
            "cached": False,
            "trace": [f"[音訊感知] 辨識結果為「{stt_text or '[無效]'}」→ 自動休眠略過雙代理翻譯。"],
        }

    # 若語音已符合使用者設定的母語，直接略過雙代理翻譯
    if is_native:
        return {
            "transcript": stt_text,
            "output": "",
            "skipped": False,
            "same_language": True,
            "detected_lang": detected_lang,
            "summary_mode": req.summary_mode,
            "cached": False,
            "trace": [
                f"[STT 轉錄] {stt_text}",
                f"[語言偵測] 語音為「{detected_lang or native_lang}」，符合母語「{native_lang}」→ 略過雙代理翻譯（0 次翻譯呼叫）。",
            ],
        }

    data = translate_with_cache(
        stt_text,
        native_lang,
        req.summary_mode,
        prefix_trace=[f"[STT 轉錄] {stt_text}（偵測語言：{detected_lang or '非母語'}）"],
    )
    return {"transcript": stt_text, "detected_lang": detected_lang, **data}