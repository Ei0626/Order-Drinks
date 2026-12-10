"""菜單資料：品名、大小的中文、單價。金額一律由這裡從 menu.json 算，不讓模型算。"""
import json
import pathlib

MENU_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "menu.json"
MENU = json.loads(MENU_PATH.read_text(encoding="utf-8"))
ITEMS = {item["id"]: item for item in MENU["items"]}
SIZE_NAMES = MENU["size_names"]            # {"M": "中杯", "L": "大杯"}
SUGAR_LEVELS = set(MENU["sugar_levels"])
ICE_LEVELS = set(MENU["ice_levels"])
SUGAR_CHOICES = list(MENU["sugar_levels"])  # 照菜單的順序：追問時列給客人選
ICE_CHOICES = list(MENU["ice_levels"])


def item_name(item_id):
    """品項 id → 品名，例如 TE03 → 四季春青茶；不知道就回「？」。"""
    return ITEMS[item_id]["name"] if item_id in ITEMS else "？"


def size_name(size):
    """大小代號 → 中文，例如 M → 中杯；不知道就回「？」。"""
    return SIZE_NAMES.get(size, "？")


def line_price(item_id, size, qty):
    """一列的金額 = 單價 × 杯數。品項或大小不知道就回 None（契約：大小不知道，金額也留空）。"""
    if item_id not in ITEMS or size not in ITEMS[item_id]["sizes"]:
        return None
    return ITEMS[item_id]["sizes"][size] * qty
