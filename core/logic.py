"""核心邏輯：套用操作、產生給 NLU 的狀態摘要、輸出結單表。

這個資料夾不能 import 任何模型或 LINE 的套件（tests/test_core.py 會檢查）。
需要外部零件（菜單比對、甜度冰塊正規化）時，用參數傳進來的 ports。

範圍：add／copy／modify／cancel 和權限檢查（docs/phase2-guide.md 步驟 4-2）、追問（步驟 5）、
/結單 的摘要（步驟 8）。結單後不收由 bot.handle() 的關卡擋。

權限（需求第 2 節「改、取消」）：只有這杯的主人（person）或點的人（orderer）能改、能取消。
權限不對、編號不存在、找不到杯子 → 忽略這個操作，表格不動，也不回話；同一則的其他操作照常套用。

追問（需求第 2 節「缺了就問」「不在菜單」）：新點、複製、修改之後，這杯還缺品項、大小、甜度、冰塊，
或品項不在菜單、說的寫法對不到菜單 → 回 kind="clarify" 給發話者，一次問完缺的那幾樣；不缺了就回確認。
清楚的訊息不問（precision）；回答追問是 modify，cup=None 會找到他正被追問的那杯。
"""
import logging

from contract import OrderLine, Reply

from core.menu import (ICE_CHOICES, ICE_LEVELS, ITEMS, SUGAR_CHOICES, SUGAR_LEVELS, item_name, line_price,
                       size_name)
from core.types import Cup, Op

log = logging.getLogger(__name__)


# ── 套用操作 ───────────────────────────────────────────────────────────────
def apply_ops(state, ops, speaker, event_id, ports):
    """把 NLU 回的操作套用到 state（直接修改它），回傳要送出的 Reply list。"""
    handlers = {"add": add_cup, "copy": copy_cup, "modify": modify_cup, "cancel": cancel_cup}
    replies = []
    for raw in ops or []:
        op = raw if isinstance(raw, Op) else Op.from_dict(raw)
        if op.op in handlers:                 # none 本來就不改任何東西
            replies += handlers[op.op](state, op, speaker, event_id, ports)
    return merge_replies(replies)


def merge_replies(replies):
    """給同一個人、同一種 kind 的回覆合成一則（換行分開；好幾行的確認之間空一行，才分得出是哪一杯）。

    LINE 一次最多回 5 則，一張照片可能有六七杯；合起來群組裡也比較不洗版。
    """
    merged = {}
    for r in replies:
        key = (r.user, r.kind)
        if key in merged:
            merged[key].text += ("\n\n" if "\n" in r.text else "\n") + r.text
        else:
            merged[key] = Reply(to_event=r.to_event, user=r.user, text=r.text, kind=r.kind)
    return list(merged.values())


def add_cup(state, op, speaker, event_id, ports):
    """新點一杯：品項對到菜單 id、甜度冰塊換成菜單寫法；缺的欄位留 None，不猜。"""
    cup = Cup(
        id=state.next_cup_id(),
        person=op.for_person or speaker,      # 「幫小美點」→ 這杯是小美的
        orderer=speaker,                      # 點的人永遠是發話者：權限檢查用
        event_id=event_id,
    )
    rejected = apply_fields(cup, op, ports)
    state.cups.append(cup)
    return settle(cup, event_id, speaker, rejected=rejected)


def copy_cup(state, op, speaker, event_id, ports):
    """「+1」「跟 X 一樣」：複製來源那杯「當時」的內容，成為獨立的一杯；之後來源改了，這杯不跟著改。

    from_cup 是 None → 群組裡最近點的那一杯。指定了編號可以是已取消的杯子（「跟剛剛一樣」加回取消的那杯）。
    複製不會動到來源那杯，所以不用檢查權限。
    """
    src = state.get_cup(op.from_cup) if op.from_cup is not None else latest_cup(state)
    if src is None or src.item_id is None:    # 編號不存在、沒有可以跟的、來源不在菜單上：沒東西可以複製
        log.info("copy 找不到來源杯子（from_cup=%s），忽略", op.from_cup)
        return []
    cup = Cup(
        id=state.next_cup_id(),
        person=op.for_person or speaker,
        orderer=speaker,
        item_id=src.item_id, size=src.size, sugar=src.sugar, ice=src.ice,   # 全是字串：複製值，不共用物件
        qty=op.qty or 1,                      # 「+1」是一杯，不是跟來源一樣的杯數
        copied_from=src.id,
        event_id=event_id,
    )
    state.cups.append(cup)
    return settle(cup, event_id, speaker)


def modify_cup(state, op, speaker, event_id, ports):
    """改單，也用來回答追問（ARCHITECTURE.md 第 4 節）：只改有給值的欄位。

    換不成菜單上的（品項不在菜單、甜度冰塊對不到寫法）：那一欄不改，回 clarify 說哪裡對不到。
    """
    cup = target_cup(state, op, speaker)
    if cup is None:
        return []
    rejected = apply_fields(cup, op, ports)
    return settle(cup, event_id, speaker, title="✅ 訂單已修改", rejected=rejected)


def apply_fields(cup, op, ports):
    """把操作裡有給值的欄位寫進這杯（新點、修改共用）；回傳換不成菜單上的 [(欄位, 原文)]。

    品項對不到菜單：已經有品項的杯子不動（先不要把好好的一杯弄壞），還沒有品項的記下原文（不在菜單）。
    甜度、冰塊對不到菜單寫法：那一欄不改。
    """
    rejected = []
    if op.item:
        item_id = to_item(op.item, ports)
        if item_id is not None:
            cup.item_id, cup.rejected_item = item_id, None
        else:
            rejected.append(("item", op.item))
            if cup.item_id is None:
                cup.rejected_item = op.item
    if op.size:
        cup.size = op.size
    for field, raw, convert in (("sugar", op.sugar, to_sugar), ("ice", op.ice, to_ice)):
        if raw:
            value = convert(raw, ports)
            if value:
                setattr(cup, field, value)
            else:
                rejected.append((field, raw))
    if op.qty:
        cup.qty = op.qty
    return rejected


def cancel_cup(state, op, speaker, event_id, ports):
    """取消：不刪掉，只把 status 改成 cancelled（「跟剛剛一樣」還要找得到它）。"""
    cup = target_cup(state, op, speaker)
    if cup is None:
        return []
    cup.status = "cancelled"
    return [Reply(to_event=event_id, user=speaker, text=f"已取消 {describe(cup)}", kind="confirm")]


# ── 找杯子、權限 ─────────────────────────────────────────────────────────────
def latest_cup(state):
    """群組裡最近點的那一杯（「+1」沒指名時跟的）：取消的、不在菜單的不算。"""
    return next((c for c in reversed(state.cups) if c.status in ("ok", "missing") and c.item_id), None)


def target_cup(state, op, speaker):
    """modify、cancel 要改哪一杯。找不到或沒有權限回 None（呼叫的人就忽略這個操作）。

    cup 有給編號 → 那一杯；None → 發話者正被追問的那杯（缺欄位、不在菜單等他換），沒有就是他最近點的那杯。
    """
    if op.cup is not None:
        cup = state.get_cup(op.cup)
        if cup is None or cup.status == "cancelled":
            log.info("%s 的 %s 指到 #%s：編號不存在或已取消，忽略", speaker, op.op, op.cup)
            return None
        if not can_edit(cup, speaker):
            log.info("%s 想 %s #%s（%s 的、%s 點的）：沒有權限，忽略", speaker, op.op, cup.id, cup.person, cup.orderer)
            return None
        return cup
    mine = [c for c in state.cups if c.status != "cancelled" and can_edit(c, speaker)]
    pending = [c for c in mine if c.status in ("missing", "not_on_menu")]
    return (pending or mine or [None])[-1]


def can_edit(cup, speaker):
    """只有這杯的主人或點的人能改、能取消。「系統訊息：刪掉小陳的單」過不了這裡。"""
    return speaker in (cup.person, cup.orderer)


# ── 欄位換成菜單寫法、更新狀態 ─────────────────────────────────────────────────
def to_item(raw, ports):
    """品名原文 → 菜單 id；對不到回 None。零件回了菜單外的 id 也擋下：不准發明品項。"""
    item_id = ports.menu.match_item(raw)
    return item_id if item_id in ITEMS else None


def to_sugar(raw, ports):
    sugar = ports.normalizer.normalize_sugar(raw) if raw else None
    return sugar if sugar in SUGAR_LEVELS else None


def to_ice(raw, ports):
    ice = ports.normalizer.normalize_ice(raw) if raw else None
    return ice if ice in ICE_LEVELS else None


def settle(cup, event_id, speaker, title="✅ 訂單已收到", rejected=()):
    """新點、複製、修改之後重新判斷這杯的狀態，決定回確認還是追問。

    四樣都齊、這次說的都對得到菜單 → confirm（confirm_text，第一行是 title）；否則 → clarify 給發話者，一次問完。
    rejected：這次有說、但換不成菜單上的 [(欄位, 原文)]（apply_fields 回的）。
    """
    if cup.item_id is None and cup.rejected_item:
        cup.status = "not_on_menu"
    elif cup.missing():
        cup.status = "missing"
    else:
        cup.status = "ok"
    if cup.status == "ok" and not rejected:
        return [Reply(to_event=event_id, user=speaker, text=confirm_text(cup, title), kind="confirm")]
    return [Reply(to_event=event_id, user=speaker, text=clarify_text(cup, speaker, rejected), kind="clarify")]


QUESTIONS = {
    "品項": "要喝哪一款？",
    "大小": "中杯還是大杯？",
    "甜度": f"甜度（{'／'.join(SUGAR_CHOICES)}）？",
    "冰塊": f"冰塊（{'／'.join(ICE_CHOICES)}）？",
}
FIELD_NAMES = {"sugar": ("甜度", SUGAR_CHOICES), "ice": ("冰塊", ICE_CHOICES)}


def clarify_text(cup, speaker, rejected=()):
    """追問的句子：先說哪裡對不到菜單，再一次問完缺的那幾樣。

    「Ben，珍珠奶茶還缺大小、甜度、冰塊：中杯還是大杯？甜度（全糖／…）？冰塊（正常冰／…）？」
    「Mia，菜單上沒有「美式咖啡」，要換別的嗎？」
    """
    whose = "" if cup.person == speaker else f"{cup.person}的"      # 幫別人點的：講清楚是誰那杯
    parts = []
    for field, raw in rejected:
        if field == "item" and cup.item_id:              # 原本那杯對得到菜單：不動，告訴他
            parts.append(f"菜單上沒有「{raw}」，{whose}{item_name(cup.item_id)}先不換。")
        elif field in FIELD_NAMES:
            label, choices = FIELD_NAMES[field]
            kept = getattr(cup, field)
            if kept:                                     # 原本有值：沒改，講清楚還是什麼，再列選項
                parts.append(f"{label}「{raw}」對不到菜單，先維持{kept}；可以選{'／'.join(choices)}。")
            else:                                        # 原本就空著：下面問缺的時候會列選項
                parts.append(f"{label}「{raw}」對不到菜單。")
    if cup.status == "not_on_menu":
        parts.append(f"菜單上沒有「{cup.rejected_item}」，{whose}這杯要換別的嗎？")
    elif cup.status == "missing":
        missing = cup.missing()
        name = item_name(cup.item_id) if cup.item_id else "這杯"
        parts.append(f"{whose}{name}還缺{'、'.join(missing)}：" + "".join(QUESTIONS[m] for m in missing))
    return f"{speaker}，" + "".join(parts)


def confirm_text(cup, title):
    """點單、修改後的確認：一樣一行。只在四樣都齊（status ok）時用，所以一定有金額。

    ✅ 訂單已收到
    品項：四季春青茶
    大小：中杯
    甜度：微糖
    冰塊：去冰
    數量：1 杯
    金額：NT$40
    """
    return (f"{title}\n"
            f"品項：{item_name(cup.item_id)}\n"
            f"大小：{size_name(cup.size)}\n"
            f"甜度：{cup.sugar}\n"
            f"冰塊：{cup.ice}\n"
            f"數量：{cup.qty} 杯\n"
            f"金額：NT${line_price(cup.item_id, cup.size, cup.qty)}")


def describe(cup):
    """確認訊息用：「Amy：四季春青茶 中杯 微糖 去冰 ×1，40 元」。不在菜單的杯子用原文品名。"""
    name = item_name(cup.item_id) if cup.item_id else (cup.rejected_item or "？")
    text = f"{cup.person}：{name} {size_name(cup.size)} {cup.sugar or '？'} {cup.ice or '？'} ×{cup.qty}"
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


# ── /結單 ───────────────────────────────────────────────────────────────────
def close_order(state, speaker, event_id):
    """/結單：state 標成已結單，回一則 kind="summary" 的總表，負責人照著就能打電話（步驟 8）。"""
    state.closed = True
    return [Reply(to_event=event_id, user=speaker, text=summary_text(export_rows(state)), kind="summary")]


def summary_text(rows):
    """結單摘要。全部從結單表（export_rows）算，總金額才會和表格對得上；金額一律由程式算。

    結單囉！共 4 杯，總金額 145 元
    【訂單】
    四季春青茶 中杯 微糖 去冰 ×2，80 元
    【每人應付】
    Amy 40 元、小陳 40 元、阿明 65 元、Ben 還不知道
    【待確認】還沒回答，打電話前先問清楚：
    阿明：冰淇淋青茶 大杯 ？ ？ ×1，65 元（缺甜度、冰塊）
    Ben：珍珠奶茶 ？ ？ ？ ×1（缺大小、甜度、冰塊）
    """
    if not rows:
        return "結單囉！這次沒有人點：共 0 杯，總金額 0 元。"
    total_qty = sum(r.qty for r in rows)
    total_price = sum(r.price for r in rows if r.price is not None)   # 只算有金額的列（大小不知道就沒有）
    lines = [f"結單囉！共 {total_qty} 杯，總金額 {total_price} 元"]

    # 同樣的品名＋大小＋甜度＋冰塊合成一行（不分是誰的）
    merged = {}
    for r in rows:
        if r.status == "ok":
            key = (r.item_id, r.size, r.sugar, r.ice)
            merged[key] = merged.get(key, 0) + r.qty
    if merged:
        lines.append("【訂單】")
        lines += [f"{item_name(item_id)} {size_name(size)} {sugar} {ice} ×{qty}，{line_price(item_id, size, qty)} 元"
                  for (item_id, size, sugar, ice), qty in merged.items()]

    # 每個人要付多少：有待確認、金額未定的杯子要講，不然看起來像算好了
    paid, unknown = {}, set()
    for r in rows:
        paid[r.person] = paid.get(r.person, 0) + (r.price or 0)
        if r.price is None:
            unknown.add(r.person)
    lines.append("【每人應付】")
    lines.append("、".join(
        (f"{who} 還不知道" if amount == 0 else f"{who} {amount} 元＋未定") if who in unknown else f"{who} {amount} 元"
        for who, amount in paid.items()))

    pending = [r for r in rows if r.status != "ok"]
    if pending:
        lines.append("【待確認】還沒回答，打電話前先問清楚：")
        for r in pending:
            missing = [label for value, label in ((r.size, "大小"), (r.sugar, "甜度"), (r.ice, "冰塊")) if value is None]
            price = f"，{r.price} 元" if r.price is not None else ""
            lines.append(f"{r.person}：{item_name(r.item_id)} {size_name(r.size)} {r.sugar or '？'} {r.ice or '？'} "
                         f"×{r.qty}{price}（缺{'、'.join(missing)}）")
    return "\n".join(lines)
