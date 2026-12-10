"""L4 語音（自架，L7）：音檔 -> 繁體中文文字。用 faster-whisper，筆電 CPU、Colab T4 都能跑。

    transcribe("phase2/dev/media/chat01_e05.m4a")
    -> "我要一杯大杯的黃金烏龍,半糖,少冰"

- 不用另外裝 ffmpeg：faster-whisper 用 PyAV 解 m4a。
- 模型等第一次用到才載入；有 GPU 就用 float16，沒有就 CPU int8。
- 模型名稱從 ASR_MODEL 讀（筆電用 small；T4 可以用 large-v3-turbo 等更大的）。
- 輸出一律簡轉繁（Whisper 的中文常常是簡體）。
- 呼叫包在 cached(["asr", 模型, 提示詞, 解碼設定, 檔案的 sha256])：CI 重播。
  改了 PROMPT 或 OPTIONS，key 就跟著變，要重錄（不會拿到舊提示詞的結果）。
- 開 vad_filter：先切掉靜音再辨識，避免 Whisper 在靜音段把提示詞原樣吐出來。
- 沒有聲音（空檔、一個 frame 都解不出來）回 ""；出錯（檔案不見、解碼失敗、模型載入失敗）
  照 ports 的約定丟 PortUnavailable。CacheMiss 照樣往外丟（score.py 記成跳過）。
"""
import hashlib
import os
from functools import lru_cache

from contract.llm_cache import CacheMiss, cached
from ports import PortUnavailable

from .zh_tw import to_traditional

MODEL = os.environ.get("ASR_MODEL", "small")
# 給 Whisper 一點提示：用繁體、這是飲料點單（它會比較會寫「微糖」「去冰」）
PROMPT = "以下是繁體中文的飲料點單：中杯、大杯，全糖、半糖、少糖、微糖、無糖，正常冰、少冰、微冰、去冰、熱的。"
# 傳給 transcribe 的設定；會影響結果，所以也放進快取的 key
OPTIONS = {"language": "zh", "beam_size": 5, "vad_filter": True}


@lru_cache(maxsize=None)
def _model():
    import ctranslate2                      # 要用才載入
    from faster_whisper import WhisperModel
    if ctranslate2.get_cuda_device_count() > 0:
        return WhisperModel(MODEL, device="cuda", compute_type="float16")
    return WhisperModel(MODEL, device="cpu", compute_type="int8")


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _decode(path):
    """音檔 -> 16 kHz 單聲道 float32。自己解：faster-whisper 內建的解碼和新版 PyAV 不合。"""
    import av
    import numpy as np
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    if not chunks:                          # 零長度、下載不完整：一個 frame 都沒有
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _run(path):
    audio = _decode(path)
    if audio.size == 0:
        return ""
    segments, _ = _model().transcribe(audio, initial_prompt=PROMPT, **OPTIONS)
    return "".join(s.text for s in segments).strip()


def transcribe(path):
    try:
        if os.path.getsize(path) == 0:      # 空檔：真的沒有聲音，不是出錯
            return ""
        text = cached(["asr", MODEL, PROMPT, OPTIONS, _sha256(path)], lambda: _run(path))
    except CacheMiss:
        raise
    except Exception as e:
        raise PortUnavailable(f"Whisper 轉文字失敗（{path}）") from e
    return to_traditional(text)


class WhisperASR:
    """ports.ASR 的零件。"""

    def transcribe(self, path):
        return transcribe(path)
