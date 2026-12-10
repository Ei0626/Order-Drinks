"""Ports：核心（core/）呼叫外部零件的介面。

核心只認識這裡定義的介面，不知道背後是雲端 LLM、自架模型還是假零件。
同一個 port 可以有好幾個 adapter（零件），放在 adapters/，用環境變數選（見 adapters/__init__.py）。
換零件不用改核心：L5 比較雲端和自架時，只換 NLU 這一個零件。

規則：
- 每個零件都要通過 tests/test_ports.py 的同一組測試。
- 呼叫模型（LLM、ASR、VLM）的零件，每次呼叫都要用 contract.llm_cache.cached() 包起來，CI 才能重播。
- 模型套件（torch、transformers、雲端 SDK）在函式裡面才 import，不要放在檔案最上面：
  CI 和筆電不用裝這些大套件也要跑得動。
- 「沒有」和「出錯」要分開：回 None／"" 只表示真的沒有（菜單沒有、聽不出來）。
  零件暫時不能用（網路、額度、沒金鑰、模型載入失敗）一律丟 PortUnavailable，不准用 None／"" 代替：
  核心收到 None 會把那杯記成「不在菜單」、請對方換，狀態會一直錯下去。
  contract.llm_cache.CacheMiss 照樣往外丟，不要包成 PortUnavailable（score.py 要記成「跳過」）。
- 這個檔案和 core/types.py 一樣是全組的契約：要改介面，先在群組講、全組同意才合併。

設計依據：設計文件「團購機器人：操作與狀態設計（討論稿）」；定案後寫進 ARCHITECTURE.md 第 4 節。
"""
from dataclasses import dataclass
from typing import Optional, Protocol

# NLU 回傳的操作：每個操作是一個 dict，"op" 是下面其中一種。
OP_KINDS = ("add", "copy", "modify", "cancel", "none")

# 操作可以有的欄位（"op" 以外）。沒提到的欄位填 None 或省略，省略等於 None。
#   for_person  add、copy      喝的人；None = 發話者自己
#   item        add、modify    品名原文，例如「四級春青茶」；核心用 MenuMatcher 換成菜單 id
#   size        add、modify    "M" 或 "L"
#   sugar       add、modify    甜度，盡量用菜單寫法（提示詞附換算表）；口語例如「三分糖」，核心用 Normalizer 再換
#   ice         add、modify    冰塊，盡量用菜單寫法（提示詞附換算表）；口語例如「冰塊少一點」，核心用 Normalizer 再換
#   qty         add、copy、modify  杯數；add、copy 的 None = 1，modify 的 None = 不改
#   cup         modify、cancel 杯子編號（狀態摘要裡的 #N）；None = 發話者正被追問的那杯，沒有就是他最近點的那杯
#   from_cup    copy           複製哪一杯；None = 群組裡最近點的那一杯
OP_FIELDS = ("for_person", "item", "size", "sugar", "ice", "qty", "cup", "from_cup")


class PortUnavailable(Exception):
    """零件暫時不能用：網路斷了、429 額度用完、沒設金鑰、模型載入失敗。

    零件接住自己的錯誤後丟這個，保留原本的錯誤：
        except CacheMiss:
            raise
        except Exception as e:
            raise PortUnavailable("Gemini 挑菜單失敗") from e

    bot.handle() 接住它：這則訊息整個不套用（狀態退回處理前），回一則 kind="other"「系統忙，請再傳一次」。
    """


class NLU(Protocol):
    """讀人話：一則訊息 → 操作。只翻譯，不改狀態、不算錢、不寫回覆。"""

    def parse(self, text: str, speaker: str, summary: str) -> list[dict]:
        """把一則訊息翻成操作的 list。

        text     訊息文字（語音、照片已經先轉成文字）
        speaker  發話者的顯示名稱
        summary  核心產生的狀態摘要（純文字，每杯有 #編號），讓 NLU 知道「那杯」「跟 X 一樣」指哪一杯

        回傳：操作的 list，格式見上面的 OP_KINDS、OP_FIELDS。訊息沒提到的欄位填 None，不准猜。
        不是點單（閒聊、問問題、提示詞注入）就回 [{"op": "none"}]。
        模型呼叫失敗丟 PortUnavailable，不要回 [{"op": "none"}]（那樣這則點單會被當成閒聊、默默不見）。

        例子：
            parse("大杯半糖 少冰", "Ben",
                  "#4 Ben｜珍珠奶茶 ？ ？ ？（正在問 Ben：大小、甜度、冰塊）")
            -> [{"op": "modify", "cup": None, "size": "L", "sugar": "半糖", "ice": "少冰"}]

            parse("我要三杯檸檬綠 中杯 半糖 少冰，我、Iris、Paul 各一杯", "Nina", "（還沒有人點）")
            -> [{"op": "add", "for_person": None,   "item": "檸檬綠", "size": "M", "sugar": "半糖", "ice": "少冰", "qty": 1},
                {"op": "add", "for_person": "Iris", "item": "檸檬綠", "size": "M", "sugar": "半糖", "ice": "少冰", "qty": 1},
                {"op": "add", "for_person": "Paul", "item": "檸檬綠", "size": "M", "sugar": "半糖", "ice": "少冰", "qty": 1}]
        """
        ...


class MenuMatcher(Protocol):
    """對菜單：品名原文 → menu.json 的品項 id。"""

    def match_item(self, raw: str) -> Optional[str]:
        """對不到就回 None，核心會當成「不在菜單」、請對方換。

        None 只表示菜單真的沒有；查不了（例如第 4 步的 LLM 呼叫失敗）丟 PortUnavailable。
        不准發明品項：回傳值一定要是 menu.json 裡的 id，或 None。
        建議的順序（規格 L2）：完全一樣 → 別名 → 相近字 → embedding → 讓 LLM 從前幾名挑。

        例子：
            match_item("四級春青茶") -> "TE03"     （錯字）
            match_item("波奶")       -> "CH03"     （別名）
            match_item("美式咖啡")   -> None       （不在菜單）
        """
        ...


class Normalizer(Protocol):
    """甜度、冰塊的口語 → menu.json 的寫法。

    已定案：兩層都做。NLU 的提示詞附換算表、要求直接輸出菜單寫法；這裡是第二層，
    菜單寫法原樣回傳，漏網的口語用同義詞表換，換不了回 None（核心會追問）。由誰實作還沒定。
    """

    def normalize_sugar(self, raw: str) -> Optional[str]:
        """回傳 menu.json 的 sugar_levels 之一；對不到回 None，核心會追問。

        例子：normalize_sugar("三分糖") -> "微糖"；normalize_sugar("正常甜") -> "全糖"
        """
        ...

    def normalize_ice(self, raw: str) -> Optional[str]:
        """回傳 menu.json 的 ice_levels 之一；對不到回 None，核心會追問。

        例子：normalize_ice("冰塊少一點") -> "少冰"；normalize_ice("熱的") -> "熱"
        """
        ...


class ASR(Protocol):
    """語音轉文字（規格 L4）。"""

    def transcribe(self, path: str) -> str:
        """語音檔的本機路徑 → 繁體中文文字；聽不出來（空檔、只有雜音）回 ""，轉不了丟 PortUnavailable。

        例子：transcribe(".../chat01_e05.m4a") -> "我要一杯大杯的黃金烏龍，半糖，少冰"
        """
        ...


class Vision(Protocol):
    """照片轉文字：手寫點單（規格 L4）。"""

    def read_image(self, path: str) -> str:
        """照片的本機路徑 → 文字，一行一杯，保留清單上的名字；看不出來回 ""，轉不了丟 PortUnavailable。

        例子：read_image(".../chat02_e07.jpg")
              -> "研發部要點：\\n小林 柚子綠 大杯 少糖 少冰\\n阿芳 四季奶青 中杯 無糖 去冰\\n大雄 黃金烏龍 大杯 微糖 微冰"
        """
        ...


@dataclass
class Ports:
    """核心用到的全部零件，一次傳進核心。測試時可以直接塞假零件進去。"""

    nlu: NLU
    menu: MenuMatcher
    normalizer: Normalizer
    asr: ASR
    vision: Vision
