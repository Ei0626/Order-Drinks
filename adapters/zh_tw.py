"""模型吐出來的中文一律轉成繁體：規格要求簡體字 0 個。"""
from functools import lru_cache


@lru_cache(maxsize=None)
def _s2t():
    import opencc                           # opencc-python-reimplemented：純 Python，CI 也裝得起來
    return opencc.OpenCC("s2twp")         # 台灣用字＋慣用詞


def to_traditional(text):
    return _s2t().convert(text or "")
