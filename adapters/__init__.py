"""零件的登記處：用環境變數選每個 port 用哪個零件，沒設定就用假零件。

    ORDER_BOT_NLU=fake          cloud（Gemini）、local（Colab T4 自架，L7）
    ORDER_BOT_MENU=fake         rules（L2 第 1–3 步，不呼叫模型）、gemini（再加第 4 步：LLM 從候選挑）
    ORDER_BOT_NORMALIZER=fake
    ORDER_BOT_ASR=fake          gemini（雲端）、whisper（自架，L7）
    ORDER_BOT_VISION=fake       gemini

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


def build(port, name):
    """建立一個零件，例如 build("nlu", "fake")。"""
    options = REGISTRY[port]
    if name not in options:
        raise ValueError(f"{port} 沒有叫 {name!r} 的零件，可以用：{', '.join(sorted(options))}")
    return options[name]()


def build_ports(**chosen):
    """照環境變數（或參數）建立全部零件。例如 build_ports(nlu="fake") 只指定 NLU，其他照環境變數。"""
    return Ports(**{port: build(port, chosen.get(port) or os.environ.get(f"ORDER_BOT_{port.upper()}", "fake"))
                    for port in REGISTRY})
