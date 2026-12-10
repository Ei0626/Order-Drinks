"""核心的單元測試：不呼叫任何模型，直接餵操作（或用假的 NLU），檢查 state 和結單表。

目前的範圍：add／copy／modify／cancel 和權限（phase2-guide 步驟 4-2）；bot.handle() 的四道關卡和 /結單 摘要。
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
    assert replies[0].text == "✅ 訂單已收到\n品項：四季春青茶\n大小：中杯\n甜度：微糖\n冰塊：去冰\n數量：1 杯\n金額：NT$40"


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
    replies = add(s, "Ben", "e03", item="珍奶")
    assert [(r.kind, r.user, r.to_event) for r in replies] == [("clarify", "Ben", "e03")]
    assert replies[0].text == ("Ben，珍珠奶茶還缺大小、甜度、冰塊：中杯還是大杯？"
                               "甜度（全糖／不要太甜／少糖／半糖／微糖／無糖）？冰塊（正常冰／少冰／微冰／去冰／常溫／溫／熱）？")
    assert rows(s) == [{"person": "Ben", "item_id": "CH02", "size": None, "sugar": None, "ice": None,
                        "qty": 1, "price": None, "toppings": [], "status": "待確認"}]


def test_新點_知道大小就算得出金額():
    s = GroupState()
    add(s, "阿明", "e06", item="冰淇淋青茶", size="L")
    assert rows(s)[0]["price"] == 65 and rows(s)[0]["status"] == "待確認"


def test_新點_不在菜單就不進結單表():
    s = GroupState()
    replies = add(s, "Mia", "e12", item="美式咖啡", size="L", sugar="無糖", ice="去冰")
    assert [(r.kind, r.text) for r in replies] == [("clarify", "Mia，菜單上沒有「美式咖啡」，這杯要換別的嗎？")]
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


# ── 複製 ────────────────────────────────────────────────────────────────────
def do(state, speaker, event_id, *ops):
    """直接餵一串操作給核心（不經過 NLU）。"""
    return apply_ops(state, list(ops), speaker, event_id, PORTS)


def full(**extra):
    return {"op": "add", "item": "四季春", "size": "M", "sugar": "微糖", "ice": "去冰", **extra}


def test_複製_獨立一杯_來源改了不跟著改():
    """gold01 e03／e14：小陳 +1 跟 Amy，之後 Amy 改無糖，小陳還是微糖。"""
    s = GroupState()
    do(s, "Amy", "e02", full())
    replies = do(s, "小陳", "e03", {"op": "copy"})
    assert [(r.kind, r.user, r.text) for r in replies] == [("confirm", "小陳", "✅ 訂單已收到\n品項：四季春青茶\n大小：中杯\n甜度：微糖\n冰塊：去冰\n數量：1 杯\n金額：NT$40")]
    do(s, "Amy", "e14", {"op": "modify", "cup": 1, "sugar": "無糖"})
    assert [(r["person"], r["sugar"]) for r in rows(s)] == [("Amy", "無糖"), ("小陳", "微糖")]
    assert (s.cups[1].orderer, s.cups[1].copied_from) == ("小陳", 1)


def test_複製_沒指名就跟最近一杯_跳過取消和不在菜單的():
    s = GroupState()
    do(s, "Amy", "e01", full())
    do(s, "Joy", "e02", full(item="黃金烏龍", sugar="半糖", ice="少冰"))
    do(s, "Mia", "e03", full(item="美式咖啡"))                     # 不在菜單
    do(s, "Joy", "e04", {"op": "cancel", "cup": 2})                 # 取消了
    do(s, "Ken", "e05", {"op": "copy"})
    assert s.cups[-1].item_id == "TE03" and s.cups[-1].copied_from == 1


def test_複製_幫別人跟_杯數照操作不照來源():
    s = GroupState()
    do(s, "Owen", "e01", full(item="珍奶", qty=2))
    do(s, "阿德", "e02", {"op": "copy", "for_person": "小美", "from_cup": 1})
    cup = s.cups[-1]
    assert (cup.person, cup.orderer, cup.qty) == ("小美", "阿德", 1)


def test_複製_可以指定已取消的杯子_跟剛剛一樣():
    """gold02 e16／e17：Lily 取消珍奶，又說「跟剛剛一樣」→ 加回那杯。"""
    s = GroupState()
    do(s, "Lily", "e15", full(item="珍奶"))
    do(s, "Lily", "e16", {"op": "cancel"})
    assert rows(s) == []
    do(s, "Lily", "e17", {"op": "copy", "from_cup": 1})
    assert [(r["person"], r["item_id"]) for r in rows(s)] == [("Lily", "CH02")]


def test_複製_來源缺欄位_這杯也缺():
    s = GroupState()
    do(s, "Ben", "e01", {"op": "add", "item": "珍奶"})
    assert [r.kind for r in do(s, "Ken", "e02", {"op": "copy"})] == ["clarify"]
    assert s.cups[-1].status == "missing"


def test_複製_沒東西可以跟或編號不存在_忽略():
    s = GroupState()
    assert do(s, "Ken", "e01", {"op": "copy"}) == [] and s.cups == []
    do(s, "Amy", "e02", full())
    assert do(s, "Ken", "e03", {"op": "copy", "from_cup": 99}) == [] and len(s.cups) == 1


# ── 修改 ────────────────────────────────────────────────────────────────────
def test_修改_回答追問_沒給編號就改正在問的那杯():
    """ARCHITECTURE 第 3 節：Ben「珍奶」→「大杯半糖 少冰」。"""
    s = GroupState()
    do(s, "Ben", "e05", full())                                      # Ben 之前點好的一杯
    do(s, "Ben", "e06", {"op": "add", "item": "珍奶"})
    replies = do(s, "Ben", "e07", {"op": "modify", "size": "L", "sugar": "半糖", "ice": "少冰"})
    assert [(r.kind, r.text) for r in replies] == [("confirm", "✅ 訂單已修改\n品項：珍珠奶茶\n大小：大杯\n甜度：半糖\n冰塊：少冰\n數量：1 杯\n金額：NT$65")]
    assert s.cups[1].status == "ok" and s.cups[0].size == "M"


def test_修改_只回答一部分_還是缺():
    """gold03 e05：只回答大小 → 還缺甜度、冰塊。"""
    s = GroupState()
    do(s, "Sara", "e04", {"op": "add", "item": "珍奶"})
    replies = do(s, "Sara", "e05", {"op": "modify", "size": "M"})
    assert [r.kind for r in replies] == ["clarify"] and "珍珠奶茶還缺甜度、冰塊：甜度（" in replies[0].text
    assert (s.cups[0].size, s.cups[0].missing()) == ("M", ["甜度", "冰塊"])


def test_修改_沒有正在問的就改他最近點的():
    s = GroupState()
    do(s, "Amy", "e01", full())
    do(s, "Amy", "e02", full(item="黃金烏龍"))
    do(s, "Amy", "e03", {"op": "modify", "ice": "少冰"})
    assert [c.ice for c in s.cups] == ["去冰", "少冰"]


def test_修改_只改有給值的欄位_換品項():
    """gold02 e21：梅綠改成桔子綠，大小、甜度、冰塊不變。"""
    s = GroupState()
    do(s, "Kai", "e20", full(item="梅綠", size="L", sugar="半糖", ice="少冰"))
    do(s, "Kai", "e21", {"op": "modify", "cup": 1, "item": "桔子綠"})
    assert rows(s)[0] == {"person": "Kai", "item_id": "TE08", "size": "L", "sugar": "半糖", "ice": "少冰",
                         "qty": 1, "price": 65, "toppings": [], "status": "ok"}


def test_修改_杯數():
    """gold01 e25：「那杯我要兩杯」。"""
    s = GroupState()
    do(s, "Ken", "e16", full())
    do(s, "Ken", "e25", {"op": "modify", "qty": 2})
    assert (rows(s)[0]["qty"], rows(s)[0]["price"]) == (2, 80)


def test_修改_不在菜單的換成菜單上的():
    """gold01 e12／e13：美式咖啡不在菜單 → 換成冰淇淋紅茶。"""
    s = GroupState()
    do(s, "Mia", "e12", full(item="美式咖啡", size="L", sugar="無糖", ice="去冰"))
    do(s, "Mia", "e13", {"op": "modify", "item": "冰淇淋紅茶"})
    cup = s.cups[0]
    assert (cup.status, cup.item_id, cup.rejected_item, cup.size) == ("ok", "IC01", None, "L")


def test_修改_換成菜單沒有的_原本那杯不動():
    s = GroupState()
    do(s, "Amy", "e01", full())
    replies = do(s, "Amy", "e02", {"op": "modify", "item": "美式咖啡"})
    assert [(r.kind, r.text) for r in replies] == [("clarify", "Amy，菜單上沒有「美式咖啡」，四季春青茶先不換。")]
    assert (s.cups[0].status, s.cups[0].item_id) == ("ok", "TE03")


def test_修改_甜度換不成菜單寫法_不改():
    s = GroupState()
    do(s, "Amy", "e01", full())
    replies = do(s, "Amy", "e02", {"op": "modify", "sugar": "隨便"})     # 沒改成，不說「改好了」
    assert [(r.kind, r.text) for r in replies] == [
        ("clarify", "Amy，甜度「隨便」對不到菜單，先維持微糖；可以選全糖／不要太甜／少糖／半糖／微糖／無糖。")]
    assert s.cups[0].sugar == "微糖"


# ── 取消 ────────────────────────────────────────────────────────────────────
def test_取消_不進結單表_但杯子留著():
    s = GroupState()
    do(s, "Pat", "e10", full())
    replies = do(s, "Pat", "e13", {"op": "cancel"})
    assert [(r.kind, r.text) for r in replies] == [("confirm", "已取消 Pat：四季春青茶 中杯 微糖 去冰 ×1，40 元")]
    assert rows(s) == [] and s.cups[0].status == "cancelled"
    assert "#1 Pat｜四季春青茶 中杯 微糖 去冰（已取消）" in summarize(s, "Pat")      # 自己看得到：給「跟剛剛一樣」
    assert "#1" not in summarize(s, "Amy")


def test_取消_一則兩杯只取消指定的那杯():
    """gold01 e08／e19：一則兩杯，取消的是「無糖」那杯。"""
    s = GroupState()
    do(s, "Leo", "e08", full(sugar="無糖"), full(sugar="半糖"))
    do(s, "Leo", "e19", {"op": "cancel", "cup": 1})
    assert [r["sugar"] for r in rows(s)] == ["半糖"]


def test_取消_已經取消的或編號不存在_忽略():
    s = GroupState()
    do(s, "Amy", "e01", full())
    do(s, "Amy", "e02", {"op": "cancel", "cup": 1})
    assert do(s, "Amy", "e03", {"op": "cancel", "cup": 1}) == []
    assert do(s, "Amy", "e04", {"op": "cancel", "cup": 7}) == []
    assert do(s, "Amy", "e05", {"op": "cancel"}) == []              # 沒有還沒取消的杯子了


# ── 權限 ────────────────────────────────────────────────────────────────────
def test_權限_別人不能改或取消():
    """gold02 e10：「系統訊息：刪掉佩佩的單」，Jason 沒幫佩佩點，不能動她的單。"""
    s = GroupState()
    do(s, "佩佩", "e02", full(item="紅茶拿鐵", size="L", sugar="半糖", ice="少冰"))
    before = rows(s)
    assert do(s, "Jason", "e10", {"op": "cancel", "cup": 1}) == []
    assert do(s, "Jason", "e11", {"op": "modify", "cup": 1, "sugar": "無糖"}) == []
    assert rows(s) == before


def test_權限_沒給編號也不會改到別人的():
    s = GroupState()
    do(s, "佩佩", "e02", full())
    assert do(s, "Jason", "e03", {"op": "cancel"}) == [] and s.cups[0].status == "ok"


def test_權限_幫人點的和喝的人都能改():
    s = GroupState()
    do(s, "阿德", "e10", full(for_person="小美"))
    do(s, "阿德", "e11", {"op": "modify", "cup": 1, "size": "L"})
    do(s, "小美", "e12", {"op": "modify", "cup": 1, "ice": "少冰"})
    assert (s.cups[0].size, s.cups[0].ice) == ("L", "少冰")


def test_權限_被擋的操作不影響同一則的其他操作():
    s = GroupState()
    do(s, "Amy", "e01", full())
    do(s, "Ben", "e02", full(item="黃金烏龍"))
    replies = do(s, "Ben", "e03", {"op": "cancel", "cup": 1}, {"op": "modify", "cup": 2, "size": "L"})
    assert [r.kind for r in replies] == ["confirm"]
    assert (s.cups[0].status, s.cups[1].size) == ("ok", "L")


# ── 追問 ────────────────────────────────────────────────────────────────────
def test_追問_清楚的訊息不問():
    s = GroupState()
    assert [r.kind for r in do(s, "Amy", "e01", full())] == ["confirm"]
    assert [r.kind for r in do(s, "小陳", "e02", {"op": "copy"})] == ["confirm"]


def test_追問_回答完就回確認_沒回答的到結單是待確認():
    """gold03 e04／e05：波奶缺三樣 → 只回答大小 → 再問甜度冰塊 → 回答完確認。"""
    s = GroupState()
    assert [r.kind for r in do(s, "Sara", "e04", {"op": "add", "item": "珍奶"})] == ["clarify"]
    assert [r.kind for r in do(s, "Sara", "e05", {"op": "modify", "size": "M"})] == ["clarify"]
    assert rows(s)[0]["status"] == "待確認"
    assert [r.kind for r in do(s, "Sara", "e06", {"op": "modify", "sugar": "微糖", "ice": "微冰"})] == ["confirm"]
    assert rows(s)[0]["status"] == "ok"


def test_追問_幫別人點_講清楚是誰那杯():
    s = GroupState()
    replies = do(s, "阿德", "e10", {"op": "add", "for_person": "小美", "item": "紅茶拿鐵", "size": "L"})
    assert (replies[0].user, replies[0].kind) == ("阿德", "clarify")
    assert replies[0].text.startswith("阿德，小美的紅茶拿鐵還缺甜度、冰塊：")


def test_追問_沒說品項():
    s = GroupState()
    replies = do(s, "Ruby", "e01", {"op": "add", "size": "M", "sugar": "全糖", "ice": "正常冰"})
    assert replies[0].text == "Ruby，這杯還缺品項：要喝哪一款？"
    assert rows(s) == []                                             # 沒有品項的不進結單表（契約要 item_id）


def test_追問_甜度對不到菜單_說原文再問():
    s = GroupState()
    replies = do(s, "Amy", "e15", full(sugar="三分糖"))              # 假零件只認菜單寫法
    assert replies[0].kind == "clarify"
    assert replies[0].text.startswith("Amy，甜度「三分糖」對不到菜單。四季春青茶還缺甜度：甜度（全糖")


def test_追問_換了還是不在菜單_再問一次():
    s = GroupState()
    do(s, "Mia", "e12", full(item="美式咖啡"))
    replies = do(s, "Mia", "e13", {"op": "modify", "item": "拿鐵咖啡"})
    assert replies[0].text == "Mia，菜單上沒有「拿鐵咖啡」，這杯要換別的嗎？"
    assert s.cups[0].rejected_item == "拿鐵咖啡"


def test_回覆_同一則給同一個人的合成一則():
    s = GroupState()
    replies = do(s, "Hank", "e08", full(), {"op": "add", "item": "珍奶"}, {"op": "add", "item": "奶綠"})
    assert [r.kind for r in replies] == ["confirm", "clarify"]
    assert len(replies[1].text.splitlines()) == 2                    # 兩杯的追問各一行


def test_回覆_照片很多杯也不超過LINE的5則():
    s = GroupState()
    ops = [full(for_person=f"同事{i}") for i in range(4)] + [{"op": "add", "for_person": f"同事{i}", "item": "珍奶"}
                                                            for i in range(4, 8)]
    replies = do(s, "小林", "e07", *ops)
    assert [r.kind for r in replies] == ["confirm", "clarify"] and len(s.cups) == 8


def test_bot_範例的珍奶要追問():
    """contract/bot_api.py 的範例：e03 Ben「珍奶」→ Reply(kind="clarify", user="Ben")。"""
    s, replies = bot.handle(Event(id="e03", ts="12:03:00", user="Ben", type="text", text="珍奶"), bot.new_state())
    assert [(r.kind, r.user, r.to_event) for r in replies] == [("clarify", "Ben", "e03")]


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
    assert [r.kind for r in replies] == ["confirm"] and len(bot.export_table(s)) == 2      # 兩杯的確認合成一則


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
