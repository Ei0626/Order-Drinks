"""核心邏輯：套用操作、產生給 NLU 的狀態摘要、輸出結單表。

這個資料夾不能 import 任何模型或 LINE 的套件（tests/test_core.py 會檢查）。
需要外部零件（菜單比對、甜度冰塊正規化）時，用參數傳進來的 ports。

目前的範圍（docs/phase2-guide.md 步驟 1）：只處理 add（新點）。
copy／modify／cancel 和結單後不收是步驟 4，追問（clarify）是步驟 5，/結單 的摘要是步驟 8。
"""
from contract import OrderLine, Reply

from core.menu import ICE_LEVELS, ITEMS, SUGAR_LEVELS, item_name, line_price, size_name
from core.types import Cup, Op


# ── 套用操作 ───────────────────────────────────────────────────────────────
def apply_ops(state, ops, speaker, event_id, ports):
    """把 NLU 回的操作套用到 state（直接修改它），回傳要送出的 Reply list。"""
    replies = []
    for raw in ops or []:
        op = raw if isinstance(raw, Op) else Op.from_dict(raw)
        if op.op == "add":
            replies += add_cup(state, op, speaker, event_id, ports)
        # copy／modify／cancel 還沒做（見檔案最上面）；none 本來就不改任何東西
    return replies


def add_cup(state, op, speaker, event_id, ports):
    """新點一杯：品項對到菜單 id、甜度冰塊換成菜單寫法；缺的欄位留 None，不猜。"""
    item_id = ports.menu.match_item(op.item) if op.item else None
    sugar = ports.normalizer.normalize_sugar(op.sugar) if op.sugar else None
    ice = ports.normalizer.normalize_ice(op.ice) if op.ice else None
    cup = Cup(
        id=state.next_cup_id(),
        person=op.for_person or speaker,      # 「幫小美點」→ 這杯是小美的
        orderer=speaker,                      # 點的人永遠是發話者：權限檢查用
        item_id=item_id if item_id in ITEMS else None,   # 零件回了菜單外的 id 也擋下：不准發明品項
        size=op.size,
        sugar=sugar if sugar in SUGAR_LEVELS else None,
        ice=ice if ice in ICE_LEVELS else None,
        qty=op.qty or 1,
        event_id=event_id,
    )
    if op.item and cup.item_id is None:       # 有說品項，但菜單上沒有
        cup.status, cup.rejected_item = "not_on_menu", op.item
    elif cup.missing():
        cup.status = "missing"
    state.cups.append(cup)
    if cup.status == "ok":
        return [Reply(to_event=event_id, user=speaker, text=describe(cup), kind="confirm")]
    return []                                 # 不在菜單、缺欄位：步驟 5 改成回 clarify


def describe(cup):
    """確認訊息用：「Amy：四季春青茶 中杯 微糖 去冰 ×1，40 元」。"""
    text = f"{cup.person}：{item_name(cup.item_id)} {size_name(cup.size)} {cup.sugar or '？'} {cup.ice or '？'} ×{cup.qty}"
    price = line_price(cup.item_id, cup.size, cup.qty)
    return text + (f"，{price} 元" if price is not None else "")


# ── 給 NLU 的狀態摘要 ─────────────────────────────────────────────────────────
def summarize(state, speaker):
    """純文字的狀態摘要，每杯一行、有 #編號、照建立順序。NLU 零件再接上「訊息：…」送給模型。

    列出 ok、missing、not_on_menu 的杯子；cancelled 只列發話者自己的（給「跟剛剛一樣」用）。
    """
    lines = [summary_line(cup) for cup in state.cups
             if cup.status != "cancelled" or speaker in (cup.person, cup.orderer)]
    return f"發話者：{speaker}\n目前的杯子：\n" + ("\n".join(lines) if lines else "（還沒有人點）")


def summary_line(cup):
    """「#4 Ben｜珍珠奶茶 ？ ？ ？（正在問 Ben：大小、甜度、冰塊）」。"""
    if cup.status == "not_on_menu":
        return f"#{cup.id} {cup.person}｜{cup.rejected_item}（不在菜單，等 {cup.orderer} 換）"
    line = f"#{cup.id} {cup.person}｜{item_name(cup.item_id)} {size_name(cup.size)} {cup.sugar or '？'} {cup.ice or '？'}"
    if cup.qty > 1:
        line += f" ×{cup.qty}"
    notes = []
    if cup.orderer != cup.person:
        notes.append(f"{cup.orderer}點的")
    if cup.copied_from:
        notes.append(f"複製 #{cup.copied_from}")
    if cup.status == "missing":
        notes.append(f"正在問 {cup.orderer}：{'、'.join(cup.missing())}")
    if cup.status == "cancelled":
        notes.append("已取消")
    return line + (f"（{'；'.join(notes)}）" if notes else "")


# ── 結單表 ─────────────────────────────────────────────────────────────────
def export_rows(state):
    """結單表：契約的 OrderLine list。

    ok → status "ok"；missing → "待確認"（缺品項的不輸出：契約規定 item_id 一定要是菜單的 id）。
    同一個人、四樣都一樣、狀態也一樣的杯子合成一列，杯數相加；金額由程式從 menu.json 算。
    """
    merged = {}                                # dict 會記住加入的順序：結單表照第一次點的順序
    for cup in state.cups:
        if cup.status not in ("ok", "missing") or cup.item_id is None:
            continue
        key = (cup.person, cup.item_id, cup.size, cup.sugar, cup.ice, "ok" if cup.status == "ok" else "待確認")
        merged[key] = merged.get(key, 0) + cup.qty
    return [OrderLine(person=person, item_id=item_id, size=size, sugar=sugar, ice=ice, qty=qty,
                      price=line_price(item_id, size, qty), status=status)
            for (person, item_id, size, sugar, ice, status), qty in merged.items()]
