"""假零件：不呼叫任何模型，結果固定。

讓 score.py、check_contract.py、測試在真零件做好之前就跑得動，也讓核心可以單獨測試。
每個類別都實作 ports.py 的一個 port，也要通過 tests/test_ports.py。
"""
import copy
import json
import pathlib

MENU_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "menu.json"


def load_menu(path=MENU_PATH):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


# contract/examples/example.jsonl 裡的訊息該回的操作（格式見 ports.py 的 OP_KINDS、OP_FIELDS）。
# 核心寫好之後，check_contract.py 跑的 5 則範例就能靠這幾則產生一張表。
EXAMPLE_OPS = {
    "我要四季春 中杯 微糖去冰": [
        {"op": "add", "for_person": None, "item": "四季春", "size": "M", "sugar": "微糖", "ice": "去冰", "qty": 1},
    ],
    "+1": [
        {"op": "copy", "for_person": None, "from_cup": None, "qty": 1},
    ],
    "珍奶": [
        {"op": "add", "for_person": None, "item": "珍奶", "size": None, "sugar": None, "ice": None, "qty": 1},
    ],
}


class FakeNLU:
    """查表：訊息原文完全一樣才回預先寫好的操作，其他一律 [{"op": "none"}]。

    canned 可以換成自己的表，例如把開發集每則訊息該回的操作手寫進去，單獨測核心的邏輯。
    """

    def __init__(self, canned=None):
        self.canned = EXAMPLE_OPS if canned is None else canned

    def parse(self, text, speaker, summary):
        ops = self.canned.get((text or "").strip())
        return copy.deepcopy(ops) if ops else [{"op": "none"}]   # 複製一份：核心改了也不會弄髒表


class FakeMenu:
    """只認菜單上一字不差的品名和別名（規格 L2 的第一步），錯字、簡稱都對不到。"""

    def __init__(self, menu=None):
        menu = menu or load_menu()
        self.lookup = {}
        for item in menu["items"]:
            self.lookup[item["name"]] = item["id"]
            for alias in item["aliases"]:
                self.lookup.setdefault(alias, item["id"])

    def match_item(self, raw):
        return self.lookup.get((raw or "").strip())


class FakeNormalizer:
    """只認 menu.json 上一字不差的寫法，「三分糖」「冰塊少一點」這類口語都回 None。"""

    def __init__(self, menu=None):
        menu = menu or load_menu()
        self.sugar_levels = set(menu["sugar_levels"])
        self.ice_levels = set(menu["ice_levels"])

    def normalize_sugar(self, raw):
        raw = (raw or "").strip()
        return raw if raw in self.sugar_levels else None

    def normalize_ice(self, raw):
        raw = (raw or "").strip()
        return raw if raw in self.ice_levels else None


class FakeASR:
    """一律回 ""（聽不出來）。不回假的點單文字：那會在表裡編造出不存在的杯子。"""

    def transcribe(self, path):
        return ""


class FakeVision:
    """一律回 ""（看不出來），理由同 FakeASR。"""

    def read_image(self, path):
        return ""
