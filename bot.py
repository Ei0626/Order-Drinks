"""接線：把 LINE（server.py）或 score.py 送來的 Event 交給核心。這裡不做任何點餐的判斷。

契約（tools/contract/bot_api.py）：
    new_state()                    -> 一個群組的狀態（core.types.GroupState）
    handle(event, state)           -> (新的 state, [Reply, ...])
    export_table(state)            -> [OrderLine, ...]：結單表

一則訊息的路線（ARCHITECTURE.md 第 3 節）：
    看過的 Event.id 跳過 → 語音、照片先轉成文字 → NLU 回操作 → 核心套用操作、回覆
每個 port 用哪個零件由環境變數 ORDER_BOT_<PORT> 決定，預設全部是假零件（adapters/__init__.py）。
"""
from adapters import build_ports
from core.logic import apply_ops, export_rows, summarize
from core.types import GroupState

_ports = None


def ports():
    """第一次用到才建立零件：import bot.py 很快，模型也等真的要用才載入。"""
    global _ports
    if _ports is None:
        _ports = build_ports()
    return _ports


def new_state():
    return GroupState()


def handle(event, state):
    if event.id in state.seen_events:          # LINE 重送同一則：只算一次
        return state, []
    state.seen_events.add(event.id)
    text = to_text(event)
    if not text:                               # 貼圖、聽不出來的語音、看不出來的照片
        return state, []
    p = ports()
    ops = p.nlu.parse(text, event.user, summarize(state, event.user))
    return state, apply_ops(state, ops, event.user, event.id, p)


def to_text(event):
    """文字訊息原樣；語音、照片交給 ASR、Vision 零件轉成文字；貼圖沒有文字。"""
    if event.type == "text":
        return (event.text or "").strip()
    if event.type == "audio" and event.file:
        return ports().asr.transcribe(event.file).strip()
    if event.type == "image" and event.file:
        return ports().vision.read_image(event.file).strip()
    return ""


def export_table(state):
    return export_rows(state)
