import time
from audio_stt import SystemAudioTranscriber
from test_stage1_dual_agent import DualAgentCoreTester


def main():
    print("正在載入語音辨識模型（首次執行會下載模型檔，請稍候）...")
    transcriber = SystemAudioTranscriber(model_size="small", language="ko")
    agent = DualAgentCoreTester(target_lang="繁體中文", latency_threshold=1.5)

    print("開始監聽系統播放音訊！請在瀏覽器或播放器播放韓文影片（按 Ctrl + C 停止）...")
    try:
        while True:
            audio = transcriber.record_chunk(seconds=4.0)
            text = transcriber.transcribe_chunk(audio)
            if text:
                agent.run_turn(text)
            else:
                print(".", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n已停止監聽。")


if __name__ == "__main__":
    main()