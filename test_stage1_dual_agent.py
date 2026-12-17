import os
import time
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 載入 .env 環境變數
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("找不到 GEMINI_API_KEY，請先在 .env 或環境變數中設定！")

client = genai.Client()
MODEL_ID = "gemini-2.5-flash"


class DualAgentCoreTester:
    def __init__(self, target_lang: str = "繁體中文", latency_threshold: float = 1.5):
        self.target_lang = target_lang
        self.latency_threshold = latency_threshold
        self.short_term_memory: list[str] = []  # 短期上下文記憶 (最近 5 句)
        self.glossary_memory: dict[str, str] = {}  # 專有名詞/流行語記憶庫

    def _is_non_speech_or_music(self, stt_text: str) -> bool:
        """Task 拆解第一步：環境狀態感知，判斷是否為純音樂/環境音/無效輸入"""
        cleaned = stt_text.strip()
        non_speech_markers = ["[音樂]", "[鼓掌]", "[笑聲]", "(音樂)", "♪", ""]
        return cleaned in non_speech_markers or len(cleaned) <= 1

    def skill_web_search(self, term: str) -> str:
        """Skill: 外部知識檢索與查證（透過 Google Search Grounding 查詢詞彙背景）"""
        if term in self.glossary_memory:
            print(f"    [Skill: Web Search] 命中快取詞庫「{term}」")
            return self.glossary_memory[term]

        print(f"    [Skill: Web Search] 自主觸發外部搜尋，查證詞彙：「{term}」...")
        prompt = (
            f"請用繁體中文、一句話（約 30 字內）簡明說明詞彙或專有名詞「{term}」"
            f"在影視或網路文化語境中的核心意思，若為韓文請說明其語感。"
        )
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}]
            ),
        )
        meaning = (response.text or "無法取得明確釋義").strip()
        self.glossary_memory[term] = meaning
        return meaning

    def translator_agent(
        self,
        stt_text: str,
        feedback: str | None = None,
        summary_mode: bool = False,
        allow_search: bool = False,
    ) -> dict:
        """
        執行代理人 (Translator Agent):
        負責上下文理解、必要時動態呼叫 Search Skill，並產出目標語言譯文。
        預設 allow_search=False 以節省免費層級 API 配額。
        """
        context_block = "\n".join(self.short_term_memory[-5:]) if self.short_term_memory else "（無前文）"
        glossary_block = (
            "\n".join([f"- {k}: {v}" for k, v in self.glossary_memory.items()])
            if self.glossary_memory
            else "（尚無詞彙紀錄）"
        )

        mode_instruction = (
            "目前系統處於「重點摘要模式」，請用極精簡、抓重點的短句翻譯（控制在 15 字內），確保跟得上快節奏畫面。"
            if summary_mode
            else "請產出自然流暢、符合母語習慣的譯文，並補全原文省略的主詞或語境。"
        )

        prompt = f"""
你是一位專業的影視即時翻譯 Agent（Translator），目標語言為「{self.target_lang}」。

【翻譯模式指示】：
{mode_instruction}

【短期上下文記憶（最近 5 句）】：
{context_block}

【已累積詞彙庫】：
{glossary_block}

【當前語音辨識原文】：
"{stt_text}"
"""
        if feedback:
            prompt += f"""
【Supervisor 監督退回/修正指令】：
{feedback}
請務必依據上述指令重新調整譯文。
"""

        prompt += """
請嚴格以 JSON 格式輸出，包含以下欄位：
{
  "unknown_term": "若原文包含可能影響理解的新興流行語、偶像/品牌專有名詞且尚未收錄於詞彙庫，請填寫該詞；否則填 null",
  "translation": "最終譯文",
  "confidence": 0.85,
  "reasoning": "簡述本次翻譯如何運用上下文或詞彙（20字內）"
}
"""

        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        result = json.loads(response.text)

        # 動態工具調用：僅在 allow_search=True 時觸發外部搜尋，避免單句消耗過多配額
        unknown_term = result.get("unknown_term")
        if allow_search and unknown_term and unknown_term not in self.glossary_memory:
            meaning = self.skill_web_search(unknown_term)
            return self.translator_agent(
                stt_text=stt_text,
                feedback=f"已透過外部搜尋查得「{unknown_term}」的意思：{meaning}。請準確融入譯文中。",
                summary_mode=summary_mode,
                allow_search=False,
            )

        return result

    def supervisor_agent(self, stt_text: str, draft: dict, elapsed_sec: float) -> dict:
        """
        監督代理人 (Supervisor Agent):
        1. 延遲監控（超過閾值建議切換摘要模式）
        2. 語意連貫度、代名詞/主詞邏輯與隱私安全審查
        """
        latency_exceeded = elapsed_sec > self.latency_threshold
        context_block = "\n".join(self.short_term_memory[-5:]) if self.short_term_memory else "（無前文）"

        prompt = f"""
你是品質與安全監督代理人（Supervisor Agent）。請審核 Translator 的翻譯初稿是否合格。

【前文脈絡】：
{context_block}

【原文】：
"{stt_text}"

【譯文初稿】：
"{draft.get('translation', '')}"

【初稿自評置信度】：
{draft.get('confidence', 0.0)}

請檢查以下項目：
1. 語意是否自然通順，有無明顯生硬機翻或代名詞（你/我/他）錯亂？
2. 是否符合前文語境（例如省略主詞是否合理補全）？
3. 是否包含個資/敏感資訊（如電話、身分證、住址、帳號）？若出現請標記需遮罩。

請嚴格以 JSON 格式輸出：
{{
  "approved": true,
  "switch_to_summary": false,
  "reason": "若 approved 為 false，請給出具體可執行的修改建議；若為 true 請填 '審核通過'"
}}
"""
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        review = json.loads(response.text)

        if latency_exceeded:
            review["switch_to_summary"] = True
            if review.get("approved"):
                review["reason"] = (
                    f"處理耗時 {elapsed_sec:.2f}s > {self.latency_threshold}s，建議下一句啟用重點摘要模式。"
                )

        return review

    def run_turn_with_trace(
        self,
        stt_text: str,
        summary_mode: bool = False,
        enable_search: bool = False,
    ) -> dict:
        """
        執行單次雙代理協作循環並回傳結構化追蹤紀錄（供 cloud_backend.py 與網頁 UI 使用）。
        預設 enable_search=False，單句一般只需 2 次 Gemini 呼叫（Translator + Supervisor）。
        """
        trace: list[str] = []
        print("\n" + "=" * 60)
        print(f"【輸入語音片段】{stt_text}")

        # Task 拆解：環境狀態感知
        if self._is_non_speech_or_music(stt_text):
            msg = "偵測為純音樂/背景音或無效片段 → 自動休眠略過，節省算力（0 次 API 呼叫）。"
            print(f"  [Task 感知決策] {msg}")
            trace.append(f"[環境感知] {msg}")
            return {
                "output": "",
                "skipped": True,
                "summary_mode": summary_mode,
                "trace": trace,
            }

        start_t = time.perf_counter()

        # 1. Translator 產出初稿
        draft = self.translator_agent(
            stt_text=stt_text,
            summary_mode=summary_mode,
            allow_search=enable_search,
        )
        draft_text = draft.get("translation", "").strip()
        confidence = draft.get("confidence", 0.0)
        reasoning = draft.get("reasoning", "")
        trace.append(
            f"[Translator 初稿] {draft_text} (置信度: {confidence} | 推理: {reasoning})"
        )
        print(f"  [Translator 初稿] {draft_text}  (置信度: {confidence})")
        print(f"    └─ 推理說明: {reasoning}")

        # 2. Supervisor 進行品質與延遲審查
        elapsed = time.perf_counter() - start_t
        review = self.supervisor_agent(stt_text=stt_text, draft=draft, elapsed_sec=elapsed)
        approved = bool(review.get("approved", True))
        reason = review.get("reason", "審核通過")
        trace.append(
            f"[Supervisor 審查] 耗時 {elapsed:.2f}s | 通過: {approved} | 說明: {reason}"
        )
        print(f"  [Supervisor 審查] 耗時 {elapsed:.2f}s | 通過: {approved} | 說明: {reason}")

        final_translation = draft_text

        # 3. 若未通過，觸發一次退回重譯（Self-Correction Loop）
        if not approved:
            next_summary = summary_mode or bool(review.get("switch_to_summary", False))
            print("  [雙代理協作] Supervisor 退回重譯 → 觸發 Translator 自我修正...")
            revised = self.translator_agent(
                stt_text=stt_text,
                feedback=reason,
                summary_mode=next_summary,
                allow_search=False,
            )
            final_translation = revised.get("translation", final_translation).strip()
            trace.append(f"[Self-Correction 修正版] {final_translation}")
            print(f"  [Translator 修正版] {final_translation}")

        # 4. 更新短期記憶
        self.short_term_memory.append(f"原文: {stt_text} -> 譯文: {final_translation}")
        print(f"  [最終上屏字幕] {final_translation}")

        return {
            "output": final_translation,
            "skipped": False,
            "summary_mode": summary_mode,
            "switch_to_summary": bool(review.get("switch_to_summary", False)),
            "trace": trace,
        }

    def run_turn(self, stt_text: str, summary_mode: bool = False) -> str | None:
        """保留相容原本介面的呼叫方式"""
        result = self.run_turn_with_trace(stt_text=stt_text, summary_mode=summary_mode)
        if result["skipped"]:
            return None
        return result["output"]


if __name__ == "__main__":
    tester = DualAgentCoreTester(target_lang="繁體中文", latency_threshold=1.5)

    test_samples = [
        "[音樂]",
        "오늘 리뷰할 제품은 진짜 갓성비 아이템이에요.",
        "가격도 착한데 성능까지 완벽해서 바로 질렀어요.",
        "솔직히 이 정도면 내돈내산 강추합니다.",
    ]

    for sample in test_samples:
        tester.run_turn(sample)

    print("\n" + "-" * 60)
    print("【已累積專有名詞/流行語記憶庫】")
    print(json.dumps(tester.glossary_memory, ensure_ascii=False, indent=2))