"""讀人話零件（adapters/nlu_cloud.py、nlu_local.py）的測試：都不呼叫模型、不載入 torch。

格式、注入那幾則的「回傳格式」在 test_ports.py（所有 NLU 零件共用、用錄好的快取重播）；
翻得準不準交給 score.py。這裡測模型回答壞掉、叫不到模型時零件怎麼反應。
"""
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ.setdefault("ORDER_BOT_LLM_CACHE", "replay")
os.environ.setdefault("ORDER_BOT_LLM_CACHE_FILE", str(ROOT / "llm_cache.jsonl"))

from adapters import nlu_cloud, nlu_local  # noqa: E402
from contract.llm_cache import CacheMiss  # noqa: E402
from ports import OP_FIELDS, PortUnavailable  # noqa: E402

MENU = json.loads((ROOT / "tools" / "menu.json").read_text(encoding="utf-8"))
NONE = [{"op": "none"}]


def test_parse_reads_ops():
    ops = nlu_cloud._parse('[{"op": "add", "item": "珍奶", "size": "L", "sugar": "半糖", "ice": "少冰", "qty": 2}]')
    assert ops == [{"op": "add", "for_person": None, "item": "珍奶", "size": "L", "sugar": "半糖",
                    "ice": "少冰", "qty": 2, "cup": None, "from_cup": None}]


@pytest.mark.parametrize("answer", ["", None, "好的！", "{壞掉的 json", "[]", "123", '[{"op": "delete_all"}]'])
def test_broken_answer_is_none(answer):
    """不是 JSON、空的、不認識的操作：沒有操作，不讓程式掛掉。"""
    assert nlu_cloud._parse(answer) == NONE


def test_code_fence_and_single_object():
    """回答包在 ``` 裡、只回一個物件沒包成陣列：也讀得出來。"""
    assert nlu_cloud._parse('```json\n{"op": "cancel", "cup": 3}\n```')[0]["cup"] == 3


def test_bad_values_become_none():
    """不合 ports 規定的值當成沒說：size 只能 M／L，杯數、編號要是 1 以上的整數，多的欄位丟掉。"""
    op = nlu_cloud._parse('[{"op": "add", "item": " ", "size": "中杯", "qty": "2", "cup": 0, '
                          '"from_cup": true, "price": 0}]')[0]
    assert set(op) == {"op", *OP_FIELDS}
    assert all(op[k] is None for k in ("item", "size", "qty", "cup", "from_cup"))


def test_extra_words_around_json():
    """小模型常在 JSON 前後多講幾句話：抓出陣列來讀。"""
    ops = nlu_cloud._parse('好的，以下是操作：\n[{"op": "cancel", "cup": 2}]\n希望有幫助！')
    assert ops[0]["op"] == "cancel" and ops[0]["cup"] == 2


def test_simplified_becomes_traditional():
    op = nlu_cloud._parse('[{"op": "add", "item": "珍珠奶茶", "for_person": "小陈", "ice": "热"}]')[0]
    assert (op["for_person"], op["ice"]) == ("小陳", "熱")


# 呼叫模型的那個函式：雲端是 _call，自架是 _generate
CALLERS = [(nlu_cloud, "_call"), (nlu_local, "_generate")]


@pytest.mark.parametrize("module, fn", CALLERS, ids=["cloud", "local"])
def test_call_error_raises_port_unavailable(module, fn, monkeypatch):
    """叫不到模型（429、沒金鑰、沒 GPU）：丟 PortUnavailable，不回 none（那樣點單會默默不見）。"""
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "off")

    def broken(system, user):
        raise ConnectionError("429 Too Many Requests")
    monkeypatch.setattr(module, fn, broken)
    with pytest.raises(PortUnavailable):
        module.parse("我要珍奶", "Amy", "（還沒有人點）")


@pytest.mark.parametrize("module", [nlu_cloud, nlu_local], ids=["cloud", "local"])
def test_cache_miss_still_raises(module, monkeypatch):
    """CacheMiss 要往外丟：score.py 才會記成「跳過」。"""
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "replay")
    with pytest.raises(CacheMiss):
        module.parse("一則一定沒錄過的訊息 " + os.urandom(8).hex(), "Amy", "（還沒有人點）")


def test_local_uses_same_prompt_and_parse(monkeypatch):
    """自架版和雲端版用同一份系統提示詞、同一套解析（L5 比較才公平）；模型回答照樣簡轉繁。"""
    seen = {}

    def fake_generate(system, user):
        seen["system"], seen["user"] = system, user
        return '[{"op": "add", "item": "珍奶", "for_person": "小陈"}]'
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "off")
    monkeypatch.setattr(nlu_local, "_generate", fake_generate)
    ops = nlu_local.parse("幫小陳點珍奶", "Amy", "（還沒有人點）")
    assert seen["system"] == nlu_cloud._system()
    assert seen["user"] == nlu_cloud._user("幫小陳點珍奶", "Amy", "（還沒有人點）")
    assert ops[0]["for_person"] == "小陳"


def test_local_import_does_not_load_torch():
    """import 零件不載入 torch：CI、筆電沒裝也跑得動，模型等第一次用到才載入。"""
    import subprocess
    code = "import sys; sys.path[:0]=['.','tools']; import adapters.nlu_local; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_prompt_uses_menu_levels():
    """甜度、冰塊的選項和菜單品名是程式從 menu.json 接進去的，不是手打的。"""
    system = nlu_cloud._system()
    assert all(level in system for level in MENU["sugar_levels"] + MENU["ice_levels"])
    assert all(item["name"] in system for item in MENU["items"])
