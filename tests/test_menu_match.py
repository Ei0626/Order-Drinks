"""L2 菜單比對的測試。不呼叫模型（第 4 步用假的 pick）。

例子都來自開發集（phase2/dev/）的訊息和 gold 的 notes。
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]          # adapters/ 在最上層；contract/ 在 tools/ 裡

from adapters import menu_match  # noqa: E402

MENU_IDS = {it["id"] for it in json.loads(menu_match._menu_path().read_text(encoding="utf-8"))["items"]}


@pytest.mark.parametrize("name, item_id", [
    ("四季春", "TE03"),          # chat01 e02：aliases
    ("珍奶", "CH02"),
    ("多多綠", "TE10"),
    ("紅茶拿鐵", "LA01"),
    ("冰淇淋紅茶", "IC01"),
    ("8冰綠", "TE09"),
    ("檸檬多多", "FR04"),        # chat02 e11
    ("梅綠", "TE07"),            # chat02 e20：梅の綠的別名
    ("桔子綠", "TE08"),
    ("波奶", "CH03"),            # chat03 e04
    ("黃金烏龍", "TE04"),
    ("柚子綠", "TE15"),          # chat02 照片
    ("四季奶青", "MK08"),
    ("布丁紅", "CH04"),          # chat03 語音
])
def test_exact(name, item_id):
    assert menu_match.lookup(name).layer == "exact"
    assert menu_match.match(name) == item_id


@pytest.mark.parametrize("name, item_id", [
    ("珍奶ㄉ", "CH02"),          # chat02 e05：注音文
    ("８冰綠", "TE09"),          # 全形數字
    ("黄金乌龙", "TE04"),        # 簡體（語音轉文字常出簡體）
    ("四級春青茶", "TE03"),      # chat01 e15：打錯字（同音）
    ("四季奶清", "MK08"),        # chat03 e20：Whisper 把「青」聽成「清」
])
def test_normalize_and_similar(name, item_id):
    assert menu_match.match(name) == item_id


@pytest.mark.parametrize("name", [
    "烏龍綠",       # chat03 e07：不在菜單
    "冬瓜檸檬",     # chat02 e18：不在菜單
    "美式咖啡",     # chat01 e12：不在菜單
    "咖啡",
    "芒果黑",       # 菜單只有芒果紅／綠／青，黑和它們都不同音
    "李子綠",       # 和荔枝綠只是近音（子／枝）：不能直接對成荔枝綠
    "梨子紅",
    "栗子青",
    "",
])
def test_not_on_menu_is_none(name):
    assert menu_match.match(name) is None


@pytest.mark.parametrize("name, item_id", [("李子綠", "IC10"), ("栗子紅", "IC09")])
def test_near_sound_goes_to_llm(name, item_id):
    """近音不直接對到，但要排進候選，讓第 4 步的 LLM 決定算不算。"""
    assert menu_match.lookup(name).layer == "none"
    seen = []
    r = menu_match.lookup(name, pick=lambda n, cands: seen.extend(c.item_id for c in cands))
    assert r.item_id is None
    assert seen and seen[0] == item_id


def test_similar_two_or_more_is_not_a_guess(tmp_path, monkeypatch):
    """同音字對到兩個以上品項：不能猜，交給下一步。真的菜單沒有互相同音的品項，用一份小菜單測。"""
    menu = {"items": [{"id": "AA01", "name": "清茶"}, {"id": "AA02", "name": "青茶"}]}
    path = tmp_path / "menu.json"
    path.write_text(json.dumps(menu, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("MENU_PATH", str(path))
    menu_match._menu.cache_clear()
    try:
        r = menu_match.lookup("輕茶")                  # 輕、清、青都念 qing
        assert (r.item_id, r.layer) == (None, "none")
        assert menu_match.match("輕茶", pick=lambda n, cands: "AA02") == "AA02"
    finally:
        menu_match._menu.cache_clear()             # MENU_PATH 由 monkeypatch 還原；下一個測試重新讀真的菜單


def test_rules_does_not_rank_candidates(monkeypatch):
    """沒傳 pick（rules 零件）就不排候選：設了 MENU_EMBED_MODEL 也不會呼叫 embedding 模型。"""
    def boom(*a, **k):
        raise AssertionError("沒有 pick 就不該排候選")
    monkeypatch.setattr(menu_match, "candidates", boom)
    assert menu_match.lookup("冬瓜檸檬") == menu_match.MatchResult(None, "none")


def test_candidates_ranked_and_from_menu():
    cands = menu_match.candidates("黃金烏龍茶", 5)
    assert len(cands) == 5
    assert all(c.item_id in MENU_IDS for c in cands)
    assert [c.score for c in cands] == sorted([c.score for c in cands], reverse=True)
    assert "TE04" in {c.item_id for c in cands}


def test_pick_chooses_from_candidates():
    r = menu_match.lookup("黃金烏龍茶", pick=lambda name, cands: "TE04")
    assert (r.item_id, r.layer) == ("TE04", "llm")


@pytest.mark.parametrize("answer", ["XX99", "LA99", "珍珠奶茶", None])
def test_pick_cannot_invent(answer):
    """LLM 回不在候選裡的東西 -> None。"""
    assert menu_match.match("冬瓜檸檬", pick=lambda name, cands: answer) is None


def test_pick_not_called_when_exact():
    def boom(name, cands):
        raise AssertionError("完全一樣就不該問 LLM")
    assert menu_match.match("珍奶", pick=boom) == "CH02"


def test_pick_error_raises_port_unavailable():
    """LLM 出錯（網路、429、沒金鑰）：丟 PortUnavailable，不能當成菜單沒有（None）。"""
    from ports import PortUnavailable

    def broken(name, cands):
        raise ConnectionError("429 Too Many Requests")
    with pytest.raises(PortUnavailable):
        menu_match.match("黃金烏龍茶", pick=broken)


def test_pick_cache_miss_still_raises():
    """CacheMiss 要往外丟：score.py 才會記成「跳過」，不是記成答錯。"""
    from contract.llm_cache import CacheMiss

    def miss(name, cands):
        raise CacheMiss("abc")
    with pytest.raises(CacheMiss):
        menu_match.match("黃金烏龍茶", pick=miss)


@pytest.mark.parametrize("answer, expected", [
    ("TE04", "TE04"), ("`TE04`", "TE04"), ("TE04。", "TE04"), ("**TE04**", "TE04"),
    ("TE04（黃金烏龍）", "TE04"), ("te04", "TE04"), ("答案TE04", "TE04"),
    ("NONE", None), ("none。", None), ("NONE（不是 TE04）", None),
    ("TE04 或 TE03", None),           # 兩個：決定不了
    ("TE040", None), ("XX99", None), ("", None), (None, None),
])
def test_pick_gemini_parses_answer(answer, expected):
    """LLM 的回答多了標點、反引號、說明也要讀得出來；不確定就 None。不呼叫模型。"""
    from adapters import menu_pick_gemini
    assert menu_pick_gemini._parse(answer, ["TE04", "TE03", "IC10"]) == expected
