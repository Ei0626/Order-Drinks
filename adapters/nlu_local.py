"""讀人話（自架，L7）：和 nlu_cloud.py 同一份系統提示詞、同一套解析，模型換成 Colab T4 上的 4-bit 開源模型。

    ORDER_BOT_NLU=local  NLU_MODEL=Qwen/Qwen2.5-7B-Instruct（預設）

- 只有 Colab T4 跑得動：要 GPU，還要 requirements.txt 裡的 transformers、bitsandbytes、accelerate（CI 不裝）。
- 模型第一次用到才載入，而且只載入一次；import 這個檔案不會載入 torch。
- 同一時間只讓一則訊息用 GPU（鎖起來）：伺服器同時收到兩則也不會載入兩份模型、擠爆記憶體。
- 呼叫包在 cached(["nlu", "local", 模型, 生成設定, 系統提示詞, 這次的輸入])：錄好之後 CI 也能重播。
- 回答壞掉 → [{"op": "none"}]；載入或生成失敗（沒 GPU、記憶體不夠）→ PortUnavailable。和雲端版一樣。
"""
import os
import threading
from functools import lru_cache

from contract.llm_cache import CacheMiss, cached
from ports import PortUnavailable

from .nlu_cloud import _parse, _system, _user

MODEL = os.environ.get("NLU_MODEL", "Qwen/Qwen2.5-7B-Instruct")
# 會影響回答的設定，也放進快取的 key。不抽樣（greedy）：同一則每次翻得一樣
GENERATE = {"max_new_tokens": 512, "do_sample": False}
_gpu = threading.Lock()


@lru_cache(maxsize=None)
def _load():
    import torch                            # 要用才載入
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)   # T4 不支援 bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, device_map="auto")
    return tokenizer, model


def _generate(system, user):
    import torch
    with _gpu:
        tokenizer, model = _load()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, **GENERATE, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def parse(text, speaker, summary):
    system, user = _system(), _user(text, speaker, summary)
    try:
        answer = cached(["nlu", "local", MODEL, GENERATE, system, user], lambda: _generate(system, user))
    except CacheMiss:
        raise
    except Exception as e:
        raise PortUnavailable("自架模型讀人話失敗") from e
    return _parse(answer)


class LocalNLU:
    """ports.NLU 的零件。"""

    def parse(self, text, speaker, summary):
        return parse(text, speaker, summary)
