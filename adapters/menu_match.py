"""L2 菜單比對：把人講的品名對到 menu.json 的 id。

不准發明品項：回傳的 id 一定在菜單裡；對不到就回 None，讓核心去「告訴他沒有、請他換」。

順序照 phase2-requirements.md 的 L2：
  1. 完全一樣：正規化（去注音、全形轉半形、簡轉繁、去空白標點）後，和品名或 aliases 一樣
  2. 同音字：字數一樣、不一樣的字都同音（不分聲調；打錯字、語音轉錯：四級春 → 四季春），
     而且只對到一個品項才算。對到兩個以上就交給下一步，不能猜
     近音（捲舌、前後鼻音不分）不在這一步直接對：李子綠 → 荔枝綠 這種會把菜單沒有的東西
     對成別的品項。近音只拿來幫第 3 步排候選，要不要算數交給第 4 步的 LLM
  3. embedding（L22）：和字面相似度一起排出前幾名候選；沒設定 MENU_EMBED_MODEL 就只用字面
  4. LLM 從前幾名挑，或回答「都不是」：pick 由呼叫的人傳進來（見 menu_pick_gemini.py）；
     沒傳就不挑、也不排候選（不呼叫任何模型），回 None。pick 出錯（網路、額度、沒金鑰）丟 PortUnavailable：
     None 只表示菜單真的沒有，出錯當成 None 的話，核心會請客人換一杯其實有的飲料

例子：
    match("珍奶ㄉ")     -> "CH02"   （1：去注音後是 aliases 的「珍奶」）
    match("四級春青茶") -> "TE03"   （2：級／季同音）
    match("烏龍綠")     -> None     （菜單沒有；字面像「烏龍茶」，但綠／茶不同音，不能猜）
    match("李子綠")     -> None     （菜單沒有；和「荔枝綠」只是近音，不直接對）
    candidates("烏龍綠", 3) -> [Candidate("TE04", "黃金烏龍", 0.8), ...]
"""
import difflib
import json
import os
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Optional

from contract.llm_cache import CacheMiss, cached
from ports import PortUnavailable

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMBED_MODEL = os.environ.get("MENU_EMBED_MODEL", "")        # 空的 = 不用 embedding
TOP_K = 5

# 注音符號（ㄅ–ㄩ、擴充）和聲調符號：注音文「珍奶ㄉ」「去冰ㄛ」
_BOPOMOFO = re.compile(r"[㄀-ㄯㆠ-ㆿˇˊˋ˙]")
_NOISE = re.compile(r"[\s\W_]+")
# 台灣常見的近音（捲舌不分、前後鼻音不分），語音轉文字也常這樣錯。
# 只用來排候選（_pinyin_str），不用來直接對到品項（見最上面第 2 步）
_NEAR = [("zh", "z"), ("ch", "c"), ("sh", "s"), ("ing", "in"), ("eng", "en"), ("ang", "an")]


@dataclass
class Candidate:
    item_id: str
    name: str
    score: float


@dataclass
class MatchResult:
    item_id: Optional[str]                  # None = 菜單沒有（或決定不了）
    layer: str                              # "exact" | "similar" | "llm" | "none"
    candidates: list = field(default_factory=list)


def _menu_path():
    if os.environ.get("MENU_PATH"):
        return pathlib.Path(os.environ["MENU_PATH"])
    for p in (ROOT / "menu.json", ROOT / "tools" / "menu.json"):
        if p.exists():
            return p
    raise FileNotFoundError("找不到 menu.json（放 repo 最上層或 tools/，或設定 MENU_PATH）")


@lru_cache(maxsize=None)
def _menu():
    """[(id, 品名, [可以叫的名字，已正規化])]"""
    data = json.loads(_menu_path().read_text(encoding="utf-8"))
    return [(it["id"], it["name"], sorted({normalize(n) for n in [it["name"], *it.get("aliases", [])]}))
            for it in data["items"]]


@lru_cache(maxsize=None)
def _s2t():
    import opencc                           # opencc-python-reimplemented：純 Python，CI 也裝得起來
    return opencc.OpenCC("s2t")


def normalize(name):
    s = unicodedata.normalize("NFKC", name or "")
    s = _BOPOMOFO.sub("", s)
    s = _NOISE.sub("", s)
    return _s2t().convert(s)


@lru_cache(maxsize=None)
def _sounds(ch):
    """一個字所有可能的讀音（不分聲調、含破音字）。不含近音。"""
    from pypinyin import Style, pinyin
    return frozenset(pinyin(ch, style=Style.NORMAL, heteronym=True)[0])


def _fold_near(p):
    """把近音併成同一種寫法：zhi → zi、qing → qin。"""
    for a, b in _NEAR:
        p = p.replace(a, b)
    return p


def _similar_chars(a, b):
    return a == b or bool(_sounds(a) & _sounds(b))


def _similar(a, b):
    return len(a) == len(b) and len(a) >= 2 and all(_similar_chars(x, y) for x, y in zip(a, b))


def _pinyin_str(s):
    """拼音字串，近音併在一起：排候選時，李子綠和荔枝綠的「音」會很像。"""
    from pypinyin import Style, lazy_pinyin
    return " ".join(_fold_near(p) for p in lazy_pinyin(s, style=Style.NORMAL))


def _lexical(q, n):
    """字面相似度：字的相似、拼音的相似，取高的那個（語音轉錯常常字不像、音像）。"""
    by_char = difflib.SequenceMatcher(None, q, n).ratio()
    by_sound = difflib.SequenceMatcher(None, _pinyin_str(q), _pinyin_str(n)).ratio()
    return max(by_char, by_sound)


@lru_cache(maxsize=None)
def _embed(text):
    """記在記憶體：菜單一百多個名字只算一次，不會每則訊息都重算。"""
    def call():
        vec = _st_model().encode(text, normalize_embeddings=True)
        return [round(float(x), 4) for x in vec]
    return tuple(cached(["embed", EMBED_MODEL, text], call))


@lru_cache(maxsize=None)
def _st_model():
    from sentence_transformers import SentenceTransformer    # 大套件：要用才載入
    return SentenceTransformer(EMBED_MODEL)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def candidates(name, k=TOP_K):
    """前 k 名候選，分數高的在前。給 LLM 挑、或給 NLU 的提示詞用。"""
    q = normalize(name)
    if not q:
        return []
    qv = _embed(q) if EMBED_MODEL else None
    out = []
    for item_id, item_name, names in _menu():
        score = max(_lexical(q, n) for n in names)
        if qv is not None:
            score = 0.5 * score + 0.5 * max(_cos(qv, _embed(n)) for n in names)
        out.append(Candidate(item_id, item_name, round(score, 3)))
    out.sort(key=lambda c: -c.score)
    return out[:k]


def lookup(name, pick: Optional[Callable] = None, k=TOP_K):
    """完整結果：對到哪個 id、在哪一步對到、候選有哪些。

    pick(name, candidates) -> item_id | None：第 4 步，讓 LLM 從候選挑。
    它回傳不在候選裡的 id 也當成 None（不准發明品項）。
    沒傳 pick 就不排候選（candidates 是空的）：rules 零件一定不呼叫模型。
    pick 丟出例外（網路、額度、沒金鑰）包成 PortUnavailable 往外丟；CacheMiss 原樣往外丟（score.py 要記成跳過）。
    """
    q = normalize(name)
    if not q:
        return MatchResult(None, "none")
    exact = {item_id for item_id, _, names in _menu() if q in names}
    if len(exact) == 1:
        return MatchResult(exact.pop(), "exact")
    similar = {item_id for item_id, _, names in _menu() if any(_similar(q, n) for n in names)}
    if len(similar) == 1:
        return MatchResult(similar.pop(), "similar")
    if pick is None:
        return MatchResult(None, "none")
    cands = candidates(name, k)
    if cands:
        try:
            chosen = pick(name, cands)
        except CacheMiss:
            raise
        except Exception as e:
            raise PortUnavailable(f"菜單比對第 4 步（LLM 挑選）失敗：「{name}」") from e
        if chosen in {c.item_id for c in cands}:
            return MatchResult(chosen, "llm", cands)
    return MatchResult(None, "none", cands)


def match(name, pick: Optional[Callable] = None):
    """品名 -> menu.json 的 id；菜單沒有就 None。"""
    return lookup(name, pick).item_id


class MenuMatch:
    """ports.MenuMatcher 的零件。pick=None 只走 1–3 步（不呼叫 LLM）；傳 pick 才有第 4 步。"""

    def __init__(self, pick: Optional[Callable] = None):
        self.pick = pick

    def match_item(self, raw):
        return match(raw, self.pick)
