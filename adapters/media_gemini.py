"""L4 語音、照片（雲端）：用 Gemini 把音檔、手寫點單照片轉成繁體中文文字。

    transcribe("phase2/dev/media/chat01_e05.m4a") -> "我要一杯大杯的黃金烏龍，半糖，少冰"
    read_image("phase2/dev/media/chat02_e07.jpg")
    -> "研發部要點：\n小林 柚子綠 大杯 少糖 少冰\n阿芳 四季奶青 中杯 無糖 去冰\n大雄 黃金烏龍 大杯 微糖 微冰"

只負責轉成文字；一張照片裡有幾個人、幾杯，交給後面讀人話的那一步。
語音的自架版在 asr_whisper.py（L7）；這裡的語音是 L5 的雲端比較組。
金鑰從 .env 的 GEMINI_API_KEY 讀；模型名稱從 GEMINI_MODEL 讀。
呼叫包在 cached([種類, 模型, 提示詞, 檔案的 sha256])：CI 重播。
空檔（0 位元組）回 ""，不呼叫模型。出錯（網路、額度、沒金鑰、檔案不見）照 ports 的約定丟 PortUnavailable，
不回 ""：回 "" 核心會當成「沒有內容」，那則點單就默默不見了。CacheMiss 照樣往外丟，score.py 要記成跳過。
"""
import hashlib
import mimetypes
import os
import pathlib
import re
from functools import lru_cache

from dotenv import load_dotenv

from contract.llm_cache import CacheMiss, cached
from ports import PortUnavailable

from .zh_tw import to_traditional

# score.py、pytest 不會幫忙讀 .env（只有 server.py 會）；已經設好的環境變數不會被蓋掉
load_dotenv(pathlib.Path(__file__).resolve().parents[1] / ".env")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")   # 2.5-flash 新帳號已經不能用

ASR_PROMPT = "把這段語音逐字聽寫成繁體中文。只輸出聽到的內容，不要加任何說明。"
IMAGE_PROMPT = ("把照片裡的手寫字逐字抄成繁體中文文字，一行照抄成一行。"
                "只輸出照片上寫的內容，不要補上照片裡沒有的東西，不要加任何說明。")


@lru_cache(maxsize=None)
def _client():
    from google import genai                # 要用才載入
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _mime(path):
    suffix = pathlib.Path(path).suffix.lower()
    return {".m4a": "audio/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        suffix, mimetypes.guess_type(str(path))[0] or "application/octet-stream")


def _ask(kind, prompt, path):
    try:
        data = pathlib.Path(path).read_bytes()
        if not data:                        # 空檔：真的沒有內容，不是出錯
            return ""

        def call():
            from google.genai import types
            part = types.Part.from_bytes(data=data, mime_type=_mime(path))
            return _client().models.generate_content(model=MODEL, contents=[prompt, part]).text

        text = cached([kind, MODEL, prompt, hashlib.sha256(data).hexdigest()], call)
    except CacheMiss:
        raise
    except Exception as e:
        raise PortUnavailable(f"Gemini {kind} 失敗（{path}）") from e
    return to_traditional((text or "").strip())


# 中文字（含全形標點）之間的空白：Gemini 聽寫常常一個字一個空格
_CJK_GAP = re.compile(r"(?<=[　-〿一-鿿＀-￯])\s+(?=[　-〿一-鿿＀-￯])")


def transcribe(path):
    return _CJK_GAP.sub("", _ask("asr", ASR_PROMPT, path))


def read_image(path):
    # 只去掉空行；行裡的空格是欄位的分隔（小林 柚子綠 大杯…），要留著
    return "\n".join(line.strip() for line in _ask("image", IMAGE_PROMPT, path).splitlines() if line.strip())


class GeminiASR:
    """ports.ASR 的零件。"""

    def transcribe(self, path):
        return transcribe(path)


class GeminiVision:
    """ports.Vision 的零件。"""

    def read_image(self, path):
        return read_image(path)
