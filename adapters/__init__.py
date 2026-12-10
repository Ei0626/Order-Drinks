"""零件的登記處：用環境變數選每個 port 用哪個零件，沒設定就用假零件。

    ORDER_BOT_NLU=fake          之後：cloud（雲端 LLM）、local（Colab T4 自架）
    ORDER_BOT_MENU=fake
    ORDER_BOT_NORMALIZER=fake
    ORDER_BOT_ASR=fake
    ORDER_BOT_VISION=fake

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


# port 名稱 → {零件名稱: 建立零件的函式}
REGISTRY = {
    "nlu": {"fake": _fake("FakeNLU")},
    "menu": {"fake": _fake("FakeMenu")},
    "normalizer": {"fake": _fake("FakeNormalizer")},
    "asr": {"fake": _fake("FakeASR")},
    "vision": {"fake": _fake("FakeVision")},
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
