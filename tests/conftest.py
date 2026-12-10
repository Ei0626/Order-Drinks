"""所有測試共用的設定。

bot.py 沒設 ORDER_BOT_* 時用真零件（adapters/__init__.py 的 DEFAULTS）。單元測試不該呼叫模型，
所以測試期間沒設的 port 一律用假零件；要測真零件的測試（test_ports.py 的「預設是真零件」）自己用 monkeypatch 改。
真零件接起來的分數交給 score.py（CI 用 --cache replay 跑）。
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]          # 和其他測試檔一樣：adapters/ 在最上層

import adapters  # noqa: E402

for _port in adapters.REGISTRY:
    os.environ.setdefault(f"ORDER_BOT_{_port.upper()}", "fake")
