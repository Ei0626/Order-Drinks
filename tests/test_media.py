"""L4 語音、照片的零件測試：每個零件都過同一組測試（換零件不會壞）。

- 輸出是字串、簡體字 0 個。
- 真的零件：和 gold 的 media_text 比，錯字率（CER）不超過 MAX_CER。
- 預設重播 llm_cache.jsonl（和 CI 一樣）；沒錄到的跳過。要錄：
    ORDER_BOT_LLM_CACHE=record python -m pytest -q tests/test_media.py
"""
import json
import os
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]          # adapters/ 在最上層；contract/ 在 tools/ 裡
os.environ.setdefault("ORDER_BOT_LLM_CACHE", "replay")
# 不管在哪個資料夾跑 pytest，都讀／寫 repo 最上層那一份（和 test_ports.py 一樣）
os.environ.setdefault("ORDER_BOT_LLM_CACHE_FILE", str(ROOT / "llm_cache.jsonl"))

from contract.llm_cache import CacheMiss  # noqa: E402
from ports import PortUnavailable  # noqa: E402

MAX_CER = 0.2
DEV = next(p for p in (ROOT / "phase2" / "dev", ROOT / "tools" / "phase2" / "dev") if p.exists())
SIMPLIFIED = set(json.loads(next(p for p in (ROOT / "contract" / "simplified_chars.json",
                                             ROOT / "tools" / "contract" / "simplified_chars.json")
                                 if p.exists()).read_text(encoding="utf-8"))["chars"])


def _gold_media():
    """[(檔案路徑, 標準答案文字)]"""
    out = []
    for gold in sorted(DEV.glob("gold*.json")):
        chat = gold.name.replace("gold", "chat").replace(".json", ".jsonl")
        events = {e["id"]: e for e in map(json.loads, (DEV / chat).read_text(encoding="utf-8").splitlines()) if e}
        for eid, text in json.loads(gold.read_text(encoding="utf-8")).get("media_text", {}).items():
            out.append((DEV / events[eid]["file"], text))
    return out


AUDIO = [(p, t) for p, t in _gold_media() if p.suffix == ".m4a"]
IMAGES = [(p, t) for p, t in _gold_media() if p.suffix != ".m4a"]


def _asr_adapters():
    from adapters import asr_whisper, media_gemini
    return {"whisper": asr_whisper.transcribe, "gemini": media_gemini.transcribe}


def _image_adapters():
    from adapters import media_gemini
    return {"gemini": media_gemini.read_image}


def _clean(s):
    return re.sub(r"[\s\W_]+", "", s)


def cer(hyp, ref):
    """錯字率：編輯距離 ÷ 標準答案字數（不算標點、空白）。"""
    hyp, ref = _clean(hyp), _clean(ref)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(len(ref), 1)


def _need(name):
    """不是 replay 就會真的呼叫模型：先確認叫得起來，叫不起來就跳過。
    （不先檢查的話，沒金鑰會丟 PortUnavailable，變成測試失敗，看不出是沒設定。）"""
    if os.environ["ORDER_BOT_LLM_CACHE"] == "replay":
        return
    if name == "gemini" and not os.environ.get("GEMINI_API_KEY"):   # media_gemini 匯入時已經讀過 .env
        pytest.skip("沒有設定 GEMINI_API_KEY（填在 .env）")
    if name == "whisper":
        pytest.importorskip("faster_whisper", reason="沒裝 faster-whisper（pip install -r requirements.txt）")


def _run(fn, path):
    try:
        return fn(str(path))
    except CacheMiss:
        pytest.skip("llm_cache.jsonl 沒錄到（用 ORDER_BOT_LLM_CACHE=record 跑一次）")


def _check_format(text):
    assert isinstance(text, str) and text.strip()
    assert not [ch for ch in text if ch in SIMPLIFIED], f"有簡體字：{text}"


@pytest.mark.parametrize("name", ["whisper", "gemini"])
@pytest.mark.parametrize("path, gold", AUDIO, ids=[p.name for p, _ in AUDIO])
def test_asr(name, path, gold):
    fn = _asr_adapters()[name]
    _need(name)
    text = _run(fn, path)
    _check_format(text)
    assert cer(text, gold) <= MAX_CER, f"{text}  ≠  {gold}"


@pytest.mark.parametrize("name", ["gemini"])
@pytest.mark.parametrize("path, gold", IMAGES, ids=[p.name for p, _ in IMAGES])
def test_image(name, path, gold):
    fn = _image_adapters()[name]
    _need(name)
    text = _run(fn, path)
    _check_format(text)
    assert cer(text, gold) <= MAX_CER, f"{text}  ≠  {gold}"
    assert len(text.strip().splitlines()) >= len(gold.splitlines()) - 1   # 一行一杯：行數要留著


ALL = [("asr", "whisper"), ("asr", "gemini"), ("image", "gemini")]


def _adapter(kind, name):
    return (_asr_adapters() if kind == "asr" else _image_adapters())[name]


@pytest.mark.parametrize("kind, name", ALL)
def test_error_raises_port_unavailable(kind, name, tmp_path):
    """檔案不見這類錯誤：丟 PortUnavailable，不能回 ""（那樣核心會當成沒有內容，點單默默不見）。"""
    with pytest.raises(PortUnavailable):
        _adapter(kind, name)(str(tmp_path / "不存在.m4a"))


@pytest.mark.parametrize("kind, name", ALL)
def test_empty_file_returns_empty(kind, name, tmp_path):
    """空檔：真的沒有內容，回 ""，也不呼叫模型（replay 模式下不會 CacheMiss）。"""
    path = tmp_path / "空的.m4a"
    path.write_bytes(b"")
    assert _adapter(kind, name)(str(path)) == ""


@pytest.mark.parametrize("kind, name", ALL)
def test_cache_miss_still_raises(kind, name, tmp_path, monkeypatch):
    """CacheMiss 要往外丟：score.py 才會記成「跳過」，不是記成「聽不出來」。"""
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "replay")
    path = tmp_path / "沒錄過.m4a"
    path.write_bytes(os.urandom(64))                     # 內容是新的：一定沒錄過
    with pytest.raises(CacheMiss):
        _adapter(kind, name)(str(path))
