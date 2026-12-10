"""L2 第 4 步（雲端）：讓 LLM 從菜單比對的前幾名候選挑一個，或回答都不是。

    from adapters import menu_match, menu_pick_gemini
    menu_match.match("黃金烏龍茶", pick=menu_pick_gemini.pick)   -> "TE04"
    menu_match.match("冬瓜檸檬", pick=menu_pick_gemini.pick)     -> None

LLM 只能回候選裡的 id；回別的，menu_match 一律當成 None（不准發明品項）。
回答裡多了標點、反引號、說明也沒關係：剛好找到一個候選 id 才算，零個、兩個以上或有 NONE 都當 None。
金鑰從 .env 的 GEMINI_API_KEY 讀；模型名稱從 GEMINI_MODEL 讀。
"""
import os
import pathlib
import re
from functools import lru_cache

from dotenv import load_dotenv

from contract.llm_cache import cached

# score.py、pytest 不會幫忙讀 .env（只有 server.py 會）；已經設好的環境變數不會被蓋掉
load_dotenv(pathlib.Path(__file__).resolve().parents[1] / ".env")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")   # 2.5-flash 新帳號已經不能用

PROMPT = """你在幫飲料店對菜單。客人說的品名是「{name}」（可能有錯字、簡稱、語音轉錯的字）。
下面是菜單上最像的幾個品項：
{lines}
如果客人說的就是其中一個（只是寫法不同），只回那個品項的 id。
如果菜單上其實沒有客人要的東西，只回 NONE。不要猜、不要解釋。"""


@lru_cache(maxsize=None)
def _client():
    from google import genai                # 要用才載入
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def pick(name, candidates):
    lines = "\n".join(f"{c.item_id}：{c.name}" for c in candidates)
    prompt = PROMPT.format(name=name, lines=lines)
    answer = cached(["menu_pick", MODEL, prompt],
                    lambda: _client().models.generate_content(model=MODEL, contents=prompt).text)
    return _parse(answer, [c.item_id for c in candidates])


def _parse(answer, ids):
    """「TE04」「`TE04`」「TE04。」「TE04（黃金烏龍）」-> "TE04"；NONE、沒有、兩個以上 -> None。"""
    answer = (answer or "").upper()

    def has(word):                          # 前後不是英數字（中文字黏著也找得到：「答案TE04」）
        return re.search(rf"(?<![A-Z0-9]){re.escape(word)}(?![A-Z0-9])", answer) is not None

    if has("NONE"):
        return None
    found = {i for i in ids if has(i.upper())}
    return found.pop() if len(found) == 1 else None
