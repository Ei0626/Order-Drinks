"""零件的登記處：用環境變數選每個 port 用哪個零件，沒設定就用 DEFAULTS（真零件）。

    ORDER_BOT_NLU=cloud         預設。也可以 local（Colab T4 自架，L7）、fake
    ORDER_BOT_MENU=gemini       預設。也可以 rules（L2 第 1–3 步，不呼叫模型）、fake
    ORDER_BOT_NORMALIZER=fake   預設（還沒有真零件）
    ORDER_BOT_ASR=whisper       預設。也可以 gemini（雲端）、fake
    ORDER_BOT_VISION=gemini     預設。也可以 fake

沒有金鑰（GEMINI_API_KEY）又沒錄過的訊息，雲端零件會丟 PortUnavailable、機器人回「系統忙」；
只想測核心、不想呼叫模型，就把 ORDER_BOT_* 設成 fake。

新零件做好後，在 REGISTRY 對應的 port 底下加一行「名稱: 建立零件的函式」，
tests/test_ports.py 會自動拿同一組測試測它。用函式包起來，是為了等真的要用才 import：
雲端 SDK、torch 很大，CI 不裝。
"""
import os

from ports import Ports


def _fake(class_name):
    def make():
        from adapters import fake
        return getattr(fake, class_name)()
    return make


def _menu_gemini():
    from adapters import menu_match, menu_pick_gemini
    return menu_match.MenuMatch(pick=menu_pick_gemini.pick)


def _part(module, class_name):
    def make():
        import importlib
        return getattr(importlib.import_module(f"adapters.{module}"), class_name)()
    return make


# port 名稱 → {零件名稱: 建立零件的函式}
REGISTRY = {
    "nlu": {"fake": _fake("FakeNLU"), "cloud": _part("nlu_cloud", "CloudNLU"), "local": _part("nlu_local", "LocalNLU")},
    "menu": {"fake": _fake("FakeMenu"), "rules": _part("menu_match", "MenuMatch"), "gemini": _menu_gemini},
    "normalizer": {"fake": _fake("FakeNormalizer")},
    "asr": {"fake": _fake("FakeASR"), "gemini": _part("media_gemini", "GeminiASR"),
            "whisper": _part("asr_whisper", "WhisperASR")},
    "vision": {"fake": _fake("FakeVision"), "gemini": _part("media_gemini", "GeminiVision")},
}

# 沒設 ORDER_BOT_<PORT> 時用的零件：真零件，所以直接跑 score.py、server.py 就是交出去的版本。
# CI 用 --cache replay 重播 llm_cache.jsonl，不用金鑰；normalizer 還沒有真零件，先用假的。
DEFAULTS = {"nlu": "cloud", "menu": "gemini", "normalizer": "fake", "asr": "whisper", "vision": "gemini"}


def build(port, name):
    """建立一個零件，例如 build("nlu", "fake")。"""
    options = REGISTRY[port]
    if name not in options:
        raise ValueError(f"{port} 沒有叫 {name!r} 的零件，可以用：{', '.join(sorted(options))}")
    return options[name]()


def build_ports(**chosen):
    """照環境變數（或參數）建立全部零件。例如 build_ports(nlu="fake") 只指定 NLU，其他照環境變數，再沒有就用 DEFAULTS。"""
    return Ports(**{port: build(port, chosen.get(port) or os.environ.get(f"ORDER_BOT_{port.upper()}", DEFAULTS[port]))
                    for port in REGISTRY})
