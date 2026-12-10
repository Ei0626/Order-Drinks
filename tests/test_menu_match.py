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
    "芒果黑",       # 同音的有三個：決定不了，不能猜
    "",
])
def test_not_on_menu_is_none(name):
    assert menu_match.match(name) is None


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
