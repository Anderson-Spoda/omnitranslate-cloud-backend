import wave
import io
import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel


class SystemAudioTranscriber:
    def __init__(self, model_size: str = "small", language: str | None = None):
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.language = language
        self.target_rate = 16000

    def record_chunk(self, seconds: float = 4.0) -> np.ndarray:
        """透過 Windows WASAPI Loopback 擷取預設喇叭的播放音訊"""
        with pyaudio.PyAudio() as p:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

            if not default_speakers["isLoopbackDevice"]:
                for loopback in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in loopback["name"]:
                        default_speakers = loopback
                        break

            native_rate = int(default_speakers["defaultSampleRate"])
            channels = int(default_speakers["maxInputChannels"])
            frames_to_read = int(native_rate * seconds)

            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=native_rate,
                frames_per_buffer=1024,
                input=True,
                input_device_index=default_speakers["index"],
            )

            raw_frames = []
            for _ in range(0, int(native_rate / 1024 * seconds)):
                raw_frames.append(stream.read(1024, exception_on_overflow=False))

            stream.stop_stream()
            stream.close()

        # 轉成 float32 單聲道並重採樣至 16000 Hz 供 Whisper 使用
        audio_int16 = np.frombuffer(b"".join(raw_frames), dtype=np.int16)
        audio_float = audio_int16.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0

        if native_rate != self.target_rate:
            duration = len(audio_float) / native_rate
            target_len = int(duration * self.target_rate)
            audio_float = np.interp(
                np.linspace(0, len(audio_float), target_len, endpoint=False),
                np.arange(len(audio_float)),
                audio_float,
            ).astype(np.float32)

        return audio_float

    def transcribe_chunk(self, audio_data: np.ndarray) -> str:
        """將 16kHz 音訊轉為文字"""
        segments, _ = self.model.transcribe(
            audio_data,
            language=self.language,
            beam_size=3,
            vad_filter=True,
        )
        return "".join(seg.text.strip() for seg in segments).strip()