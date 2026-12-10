"""核心的單元測試：不呼叫任何模型，直接餵操作（或用假的 NLU），檢查 state 和結單表。

目前的範圍：操作只有 add（新點，phase2-guide 步驟 1）；bot.handle() 的四道關卡和 /結單 摘要。
之後每做一種操作，就在這裡加測試。
"""
import ast
import dataclasses
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import pytest  # noqa: E402

import bot  # noqa: E402
from adapters.fake import FakeASR, FakeMenu, FakeNLU, FakeNormalizer, FakeVision  # noqa: E402
from contract import Event  # noqa: E402
from contract.llm_cache import CacheMiss  # noqa: E402
from core.logic import apply_ops, close_order, export_rows, summarize  # noqa: E402
from core.types import GroupState, Op  # noqa: E402
from ports import OP_FIELDS, PortUnavailable, Ports  # noqa: E402

PORTS = Ports(nlu=FakeNLU(), menu=FakeMenu(), normalizer=FakeNormalizer(), asr=FakeASR(), vision=FakeVision())


def add(state, speaker, event_id, **fields):
    """直接餵一個 add 操作給核心（不經過 NLU）。"""
    return apply_ops(state, [{"op": "add", **fields}], speaker, event_id, PORTS)


def rows(state):
    return [dataclasses.asdict(r) for r in export_rows(state)]


# ── 型別 ────────────────────────────────────────────────────────────────────
def test_Op的欄位和ports一致():
    assert tuple(f.name for f in dataclasses.fields(Op))[1:] == OP_FIELDS


def test_Op_不合規定的值當成沒說():
    op = Op.from_dict({"op": "delete_all", "size": "大杯", "qty": 0, "cup": "3", "item": "  ", "price": 0})
    assert op.op == "none"
    assert (op.size, op.qty, op.cup, op.item) == (None, None, None, None)
    assert Op.from_dict("不是 dict").op == "none"
    assert Op.from_dict({"op": "add", "qty": True}).qty is None      # True 不是杯數


# ── 新點 ────────────────────────────────────────────────────────────────────
def test_新點_四樣都齊():
    s = GroupState()
    replies = add(s, "Amy", "e01", item="四季春", size="M", sugar="微糖", ice="去冰")
    assert rows(s) == [{"person": "Amy", "item_id": "TE03", "size": "M", "sugar": "微糖", "ice": "去冰",
                        "qty": 1, "price": 40, "toppings": [], "status": "ok"}]
    assert [(r.kind, r.user, r.to_event) for r in replies] == [("confirm", "Amy", "e01")]
    assert replies[0].text == "Amy：四季春青茶 中杯 微糖 去冰 ×1，40 元"


def test_新點_幫別人點():
    s = GroupState()
    add(s, "阿德", "e10", for_person="小美", item="紅茶拿鐵", size="L", sugar="少糖", ice="少冰")
    cup = s.cups[0]
    assert (cup.person, cup.orderer) == ("小美", "阿德")
    assert rows(s)[0]["person"] == "小美"


def test_新點_一則好幾杯():
    s = GroupState()
    ops = [{"op": "add", "for_person": who, "item": "檸檬綠", "size": "M", "sugar": "半糖", "ice": "少冰"}
           for who in (None, "Iris", "Paul")]
    apply_ops(s, ops, "Nina", "e16", PORTS)
    assert [r["person"] for r in rows(s)] == ["Nina", "Iris", "Paul"]
    assert all(c.orderer == "Nina" for c in s.cups)


def test_新點_缺欄位是待確認_不知道的留空():
    s = GroupState()
    assert add(s, "Ben", "e03", item="珍奶") == []          # 步驟 5 才會回 clarify
    assert rows(s) == [{"person": "Ben", "item_id": "CH02", "size": None, "sugar": None, "ice": None,
                        "qty": 1, "price": None, "toppings": [], "status": "待確認"}]


def test_新點_知道大小就算得出金額():
    s = GroupState()
    add(s, "阿明", "e06", item="冰淇淋青茶", size="L")
    assert rows(s)[0]["price"] == 65 and rows(s)[0]["status"] == "待確認"


def test_新點_不在菜單就不進結單表():
    s = GroupState()
    assert add(s, "Mia", "e12", item="美式咖啡", size="L", sugar="無糖", ice="去冰") == []
    assert rows(s) == []
    assert (s.cups[0].status, s.cups[0].rejected_item) == ("not_on_menu", "美式咖啡")


def test_新點_零件回了菜單外的id也擋下():
    class BadMenu:
        def match_item(self, raw):
            return "XX99"
    s = GroupState()
    apply_ops(s, [{"op": "add", "item": "神秘飲料", "size": "M", "sugar": "微糖", "ice": "去冰"}], "Amy", "e01",
              dataclasses.replace(PORTS, menu=BadMenu()))
    assert rows(s) == [] and s.cups[0].status == "not_on_menu"


def test_新點_杯數和金額():
    s = GroupState()
    add(s, "Owen", "e03", item="珍珠奶茶", size="M", sugar="無糖", ice="去冰", qty=2)
    assert (rows(s)[0]["qty"], rows(s)[0]["price"]) == (2, 110)


def test_結單表_同一個人一樣的杯子合成一列():
    s = GroupState()
    for event_id in ("e01", "e02"):
        add(s, "Amy", event_id, item="四季春", size="M", sugar="微糖", ice="去冰")
    assert [(r["qty"], r["price"]) for r in rows(s)] == [(2, 80)]


# ── 狀態摘要 ─────────────────────────────────────────────────────────────────
def test_狀態摘要_每杯一行有編號():
    s = GroupState()
    add(s, "Amy", "e01", item="四季春", size="M", sugar="微糖", ice="去冰")
    add(s, "阿德", "e02", for_person="小美", item="紅茶拿鐵", size="L", sugar="少糖", ice="少冰")
    add(s, "Ben", "e03", item="珍奶")
    add(s, "Mia", "e04", item="美式咖啡")
    assert summarize(s, "Ben").splitlines() == [
        "發話者：Ben",
        "目前的杯子：",
        "#1 Amy｜四季春青茶 中杯 微糖 去冰",
        "#2 小美｜紅茶拿鐵 大杯 少糖 少冰（阿德點的）",
        "#3 Ben｜珍珠奶茶 ？ ？ ？（正在問 Ben：大小、甜度、冰塊）",
        "#4 Mia｜美式咖啡（不在菜單，等 Mia 換）",
    ]
    assert summarize(GroupState(), "Amy").endswith("（還沒有人點）")


# ── bot.py 接線 ───────────────────────────────────────────────────────────────
def test_bot_重送和貼圖():
    s = bot.new_state()
    e = Event(id="e01", ts="12:00:05", user="Amy", type="text", text="我要四季春 中杯 微糖去冰")
    s, first = bot.handle(e, s)
    s, again = bot.handle(e, s)
    s, sticker = bot.handle(Event(id="e02", ts="12:00:06", user="Kevin", type="sticker"), s)
    assert len(first) == 1 and again == [] and sticker == []
    assert len(bot.export_table(s)) == 1


def text_event(event_id, user, text):
    return Event(id=event_id, ts="12:00:00", user=user, type="text", text=text)


def test_bot_結單_貼出總表_金額和結單表一致():
    s = bot.new_state()
    for e in (text_event("e01", "Amy", "我要四季春 中杯 微糖去冰"), text_event("e02", "Ben", "珍奶")):
        s, _ = bot.handle(e, s)
    s, replies = bot.handle(text_event("e03", "Amy", " /結單 "), s)
    assert s.closed
    assert [(r.kind, r.user, r.to_event) for r in replies] == [("summary", "Amy", "e03")]
    total = sum(r.price for r in bot.export_table(s) if r.price is not None)
    assert replies[0].text.splitlines() == [
        f"結單囉！共 2 杯，總金額 {total} 元",
        "【訂單】",
        "四季春青茶 中杯 微糖 去冰 ×1，40 元",
        "【每人應付】",
        "Amy 40 元、Ben 還不知道",
        "【待確認】還沒回答，打電話前先問清楚：",
        "Ben：珍珠奶茶 ？ ？ ？ ×1（缺大小、甜度、冰塊）",
    ]


def test_結單摘要_待確認但知道大小的也算進總金額():
    """score.py 的總金額是結單表所有有金額的列相加，待確認的也算。"""
    s = GroupState()
    add(s, "Amy", "e01", item="四季春", size="M", sugar="微糖", ice="去冰")
    add(s, "Amy", "e02", item="四季春", size="M", sugar="微糖", ice="去冰")
    add(s, "阿明", "e03", item="冰淇淋青茶", size="L")          # 缺甜度、冰塊，但金額已經確定
    add(s, "阿明", "e04", item="珍奶")                           # 大小不知道：金額未定
    text = close_order(s, "Amy", "e05")[0].text
    assert text.startswith("結單囉！共 4 杯，總金額 145 元")
    assert "四季春青茶 中杯 微糖 去冰 ×2，80 元" in text
    assert "Amy 80 元、阿明 65 元＋未定" in text
    assert "阿明：冰淇淋青茶 大杯 ？ ？ ×1，65 元（缺甜度、冰塊）" in text
    assert "阿明：珍珠奶茶 ？ ？ ？ ×1（缺大小、甜度、冰塊）" in text


def test_bot_結單_沒有人點():
    s, replies = bot.handle(text_event("e01", "Amy", "/結單"), bot.new_state())
    assert replies[0].kind == "summary" and replies[0].text.strip()


class ExplodingNLU:
    """被呼叫就失敗：證明關卡擋下的訊息不會呼叫模型。"""

    def parse(self, text, speaker, summary):
        raise AssertionError("關卡擋下的訊息不該呼叫 NLU")


def test_bot_結單後_不改表_回一句已經結單_不呼叫模型(monkeypatch):
    s = bot.new_state()
    s, _ = bot.handle(text_event("e01", "Amy", "我要四季春 中杯 微糖去冰"), s)
    s, _ = bot.handle(text_event("e02", "Amy", "/結單"), s)
    table = bot.export_table(s)
    monkeypatch.setattr(bot, "_ports", dataclasses.replace(PORTS, nlu=ExplodingNLU()))
    s, late = bot.handle(text_event("e03", "阿德", "我要四季春 中杯 微糖去冰"), s)
    s, again = bot.handle(text_event("e04", "Amy", "/結單"), s)           # 再打一次也不重貼總表
    s, sticker = bot.handle(Event(id="e05", ts="12:00:09", user="Kevin", type="sticker"), s)
    assert [(r.kind, r.user, r.text) for r in late] == [("other", "阿德", bot.CLOSED)]
    assert [r.kind for r in again] == ["other"] and sticker == []
    assert bot.export_table(s) == table


def test_bot_結單指令只認文字訊息():
    s, replies = bot.handle(Event(id="e01", ts="12:00:00", user="Amy", type="image", text="/結單"), bot.new_state())
    assert not s.closed and replies == []


class TwoCupsNLU:
    """一則點兩杯：第二杯查菜單時零件才出錯，測「套用到一半」的情況。"""

    def parse(self, text, speaker, summary):
        return [{"op": "add", "item": "四季春", "size": "M", "sugar": "微糖", "ice": "去冰"},
                {"op": "add", "item": "珍奶", "size": "L", "sugar": "半糖", "ice": "少冰"}]


class FlakyMenu:
    """第二次以後才出錯（第一杯已經加進狀態了）。"""

    def __init__(self, error):
        self.calls, self.error = 0, error

    def match_item(self, raw):
        self.calls += 1
        if self.calls >= 2:
            raise self.error
        return FakeMenu().match_item(raw)


def test_bot_零件暫時不能用_整則不算_回系統忙(monkeypatch):
    s = bot.new_state()
    e = Event(id="e01", ts="12:00:05", user="Amy", type="text", text="四季春跟珍奶")
    monkeypatch.setattr(bot, "_ports", dataclasses.replace(PORTS, nlu=TwoCupsNLU(),
                                                           menu=FlakyMenu(PortUnavailable("429"))))
    s, replies = bot.handle(e, s)
    assert s.cups == [] and bot.export_table(s) == []          # 第一杯也退回：不會只記一半
    assert [(r.kind, r.user, r.to_event, r.text) for r in replies] == [("other", "Amy", "e01", bot.BUSY)]
    # Event.id 沒有記住：零件好了以後，LINE 重送同一則會再試一次
    monkeypatch.setattr(bot, "_ports", dataclasses.replace(PORTS, nlu=TwoCupsNLU()))
    s, replies = bot.handle(e, s)
    assert [r.kind for r in replies] == ["confirm", "confirm"] and len(bot.export_table(s)) == 2


def test_bot_CacheMiss_不能被接住(monkeypatch):
    """score.py 要看到 CacheMiss 才會記成「跳過」；被當成系統忙的話會變成答錯。"""
    monkeypatch.setattr(bot, "_ports", dataclasses.replace(PORTS, nlu=TwoCupsNLU(),
                                                           menu=FlakyMenu(CacheMiss("abc"))))
    with pytest.raises(CacheMiss):
        bot.handle(Event(id="e01", ts="12:00:05", user="Amy", type="text", text="四季春跟珍奶"), bot.new_state())


# ── 架構規則 ─────────────────────────────────────────────────────────────────
FORBIDDEN = {"google", "openai", "anthropic", "torch", "transformers", "linebot", "requests",
             "urllib", "http", "adapters", "server", "bot"}


def test_核心不import模型或LINE的套件():
    for path in (ROOT / "core").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            bad = [n for n in names if n.split(".")[0] in FORBIDDEN]
            assert not bad, f"core/{path.name} import 了 {bad}：模型、LINE 的東西放 adapters/ 或 server.py"
