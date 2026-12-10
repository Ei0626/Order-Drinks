"""所有測試共用的設定。

零件出錯時會照 ports 的約定回 None／""，只在 log 記一筆錯誤，不丟例外（不要讓核心整則失敗）。
但這樣在測試裡，「呼叫模型失敗 → 回 None」會剛好等於「菜單沒有 → 回 None」，測試照樣通過，
用 record 模式錄快取時什麼都沒錄到也看不出來。

所以：測試期間零件（adapters.*）記了錯誤 log，這個測試就算失敗。
本來就要測「出錯回 None／""」的測試，加上 @pytest.mark.expect_adapter_error。
"""
import logging

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "expect_adapter_error: 這個測試本來就會讓零件出錯（不檢查錯誤 log）")


@pytest.fixture(autouse=True)
def _adapter_errors_fail(request, caplog):
    yield
    if request.node.get_closest_marker("expect_adapter_error"):
        return
    errors = [r for r in caplog.get_records("call")
              if r.levelno >= logging.ERROR and r.name.startswith("adapters.")]
    if errors:
        first = errors[0]
        detail = f"{first.getMessage()}\n{first.exc_text or ''}".strip()
        pytest.fail(f"零件出錯被接住了（回 None／\"\"），但這個測試沒預期會出錯：\n{detail[:800]}",
                    pytrace=False)
