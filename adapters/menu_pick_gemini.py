"""L2 第 4 步（雲端）：讓 LLM 從菜單比對的前幾名候選挑一個，或回答都不是。

    from adapters import menu_match, menu_pick_gemini
    menu_match.match("黃金烏龍茶", pick=menu_pick_gemini.pick)   -> "TE04"
    menu_match.match("冬瓜檸檬", pick=menu_pick_gemini.pick)     -> None

LLM 只能回候選裡的 id；回別的，menu_match 一律當成 None（不准發明品項）。
金鑰從 .env 的 GEMINI_API_KEY 讀；模型名稱從 GEMINI_MODEL 讀。
"""
import os
from functools import lru_cache

from contract.llm_cache import cached

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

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
    answer = (answer or "").strip().upper()
    return None if answer == "NONE" else answer
