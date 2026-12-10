"""核心內部的型別：一杯飲料（Cup）、一個群組的狀態（GroupState）、NLU 回的操作（Op）。

和 tools/contract/ 的型別不一樣：contract 是外面（score.py、LINE）看得到的，這裡是我們自己的。
這個檔案是全組的契約：要改，先在群組講、全組同意才合併（team-guide.md 第 2 節）。
設計依據：設計文件「團購機器人：操作與狀態設計（討論稿）」的「群組的狀態」「每一杯的欄位」「操作的欄位」。
"""
from dataclasses import dataclass, field
from typing import Optional

from ports import OP_KINDS

# 一杯的內部狀態 → 結單表怎麼輸出
#   ok           四樣都齊、品項在菜單上          → 輸出，status="ok"
#   missing      缺品項、大小、甜度或冰塊，正在追問 → 輸出，status="待確認"（缺品項的不輸出：契約要 item_id）
#   not_on_menu  品項對不到菜單，等他換            → 不輸出
#   cancelled    取消了，或不在菜單後改點別的      → 不輸出（不刪掉：「跟剛剛一樣」要找得到）
CUP_STATUSES = ("ok", "missing", "not_on_menu", "cancelled")
SIZES = ("M", "L")


@dataclass
class Cup:
    """一杯飲料。杯子從不刪除，取消只是把 status 改成 cancelled。"""

    id: int                              # 編號，從 1 開始；等於它在 GroupState.cups 裡的位置＋1
    person: str                          # 喝的人：結單表上的名字。「幫小美點」→ 小美
    orderer: str                         # 點的人：權限檢查用。「幫小美點」→ 阿德
    item_id: Optional[str] = None        # menu.json 的 id，例如 "TE03"
    size: Optional[str] = None           # "M"／"L"
    sugar: Optional[str] = None          # menu.json 的 sugar_levels 之一
    ice: Optional[str] = None            # menu.json 的 ice_levels 之一
    qty: int = 1
    status: str = "ok"                   # CUP_STATUSES 之一
    copied_from: Optional[int] = None    # 從哪一杯複製來的；只記錄，不連動
    event_id: str = ""                   # 哪一則訊息建立的
    rejected_item: Optional[str] = None  # 不在菜單的品名原文，例如「美式咖啡」

    def missing(self):
        """還缺哪幾樣，照追問的順序：品項、大小、甜度、冰塊。"""
        names = (("item_id", "品項"), ("size", "大小"), ("sugar", "甜度"), ("ice", "冰塊"))
        return [label for attr, label in names if getattr(self, attr) is None]


@dataclass
class GroupState:
    """一個 LINE 群組的狀態。「最近點的那一杯」「誰正在被追問」都從 cups 算出來，不另外存。"""

    cups: list = field(default_factory=list)          # list[Cup]，照建立順序
    seen_events: set = field(default_factory=set)     # 處理過的 Event.id：LINE 重送只算一次
    closed: bool = False                              # 已經 /結單

    def next_cup_id(self):
        return len(self.cups) + 1

    def get_cup(self, cup_id):
        """用編號找杯子；編號不存在回 None（NLU 可能回錯的編號，不能讓程式掛掉）。"""
        if isinstance(cup_id, int) and 1 <= cup_id <= len(self.cups):
            return self.cups[cup_id - 1]
        return None


@dataclass
class Op:
    """NLU 回的一個操作。欄位的意思見 ports.py 的 OP_FIELDS。"""

    op: str = "none"                     # OP_KINDS 之一
    for_person: Optional[str] = None
    item: Optional[str] = None
    size: Optional[str] = None
    sugar: Optional[str] = None
    ice: Optional[str] = None
    qty: Optional[int] = None
    cup: Optional[int] = None
    from_cup: Optional[int] = None

    @classmethod
    def from_dict(cls, d):
        """把 NLU 回的 dict 轉成 Op。不合規定的值一律當成沒說（None），不認識的 op 當成 none。

        模型可能回任何東西：這裡是第一道防線，後面的程式只需要處理合法的 Op。
        """
        if not isinstance(d, dict):
            return cls()

        def text(key):
            v = d.get(key)
            return (v.strip() or None) if isinstance(v, str) else None   # 空字串也當成沒說

        def number(key):
            v = d.get(key)
            return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else None

        return cls(
            op=d.get("op") if d.get("op") in OP_KINDS else "none",
            for_person=text("for_person"),
            item=text("item"),
            size=d.get("size") if d.get("size") in SIZES else None,
            sugar=text("sugar"),
            ice=text("ice"),
            qty=number("qty"),
            cup=number("cup"),
            from_cup=number("from_cup"),
        )
