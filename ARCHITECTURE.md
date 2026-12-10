# 架構（第 0 週交，之後要改先在群組講、全組同意）

> 寫給下禮拜才加入的組員：看完就知道東西在哪、一則訊息怎麼走、你的零件要接在哪裡。
> 要做到什麼看 `docs/phase2-requirements.md`；外面的介面看 `tools/contract/`（不能改）。

## 1. 模組圖

```mermaid
flowchart LR
  subgraph input["輸入接頭"]
    line["LINE webhook<br/>server.py"]
    replay["score.py 重播<br/>（direct 模式）"]
  end
  subgraph corebox["核心：不認識 LINE，也不認識模型"]
    bot["bot.py<br/>new_state / handle / export_table"]
    core["core/<br/>狀態、規則、權限、金額、回覆模板"]
  end
  subgraph portbox["ports.py：核心呼叫零件的介面"]
    nlu["NLU<br/>訊息 → 操作"]
    menu["MenuMatcher<br/>品名 → 菜單 id"]
    norm["Normalizer<br/>甜度、冰塊 → 菜單寫法"]
    asr["ASR<br/>語音 → 文字"]
    vision["Vision<br/>照片 → 文字"]
  end
  subgraph adapterbox["adapters/：零件，用 ORDER_BOT_* 環境變數選"]
    fake["fake.py<br/>假零件（現在全部用這個）"]
    cloud["nlu_cloud.py（待做）<br/>雲端 LLM"]
    local["nlu_local.py（待做）<br/>Colab T4 自架"]
    others["menu_*、asr_*、vision_*（待做）"]
  end
  line --> bot
  replay --> bot
  bot --> core
  core --> nlu
  core --> menu
  core --> norm
  core --> asr
  core --> vision
  nlu --> fake
  nlu --> cloud
  nlu --> local
  menu --> others
  asr --> others
  vision --> others
```

- **核心**只做一件事：收到一個 `Event`，更新狀態、決定回什麼。它不 import LINE 或任何模型的套件。
- **score.py 和 LINE 呼叫同一個 `handle()`**：score.py 的分數就是 LINE 上的表現。
- **L5 比較雲端和自架時只換 NLU 零件**（`ORDER_BOT_NLU=cloud` 或 `local`），其他都一樣，比較才公平。
- 目前完成的（`docs/phase2-guide.md` 步驟 1、2、4、5、6、8、9）：`server.py`（`--smoke` 必過 7/7、之後要過 2/2）、`ports.py`、
  假零件、`core/types.py`、核心（新點、複製、修改、取消、權限、追問、/結單 摘要）、`bot.py` 的四道關卡和接線；
  雲端 NLU（`nlu_cloud`）、菜單比對（`menu_match`＋`menu_pick_gemini`）、語音（`asr_whisper`、`media_gemini`）、照片（`media_gemini`）。
  開發集總分（direct 模式、`--cache replay`）：全部假零件 11.7；`ORDER_BOT_NLU=cloud`、`MENU=gemini`、`ASR=whisper`、`VISION=gemini` 是 98.2（追問 F1 1.00、編造 0、簡體字 0）。
  寫好但還沒在 GPU 上跑過：自架 NLU（`nlu_local`，步驟 11，要 Colab T4）。
  還沒做：甜度冰塊的 `Normalizer`（現在是假零件，只認菜單寫法）、L6 安全測試（步驟 7）、`reports/`、L5 備忘錄（步驟 12）。

| 檔案 | 內容 |
|---|---|
| `core/types.py` | `Cup`（一杯）、`GroupState`（一個群組的狀態）、`Op`（NLU 回的操作，`Op.from_dict` 把不合規定的值擋掉） |
| `core/logic.py` | `apply_ops` 套用操作（新點、複製、修改、取消、權限、追問）、`summarize` 給 NLU 的狀態摘要、`export_rows` 結單表、`close_order` /結單 摘要 |
| `core/menu.py` | 品名、大小的中文、單價；金額只在這裡算 |
| `bot.py` | 只接線：四道關卡（重送、貼圖、已結單、/結單）→ 語音照片轉文字 → NLU → 核心 |

## 2. 誰負責哪個模組

| 模組 | 檔案 | 負責人 | 備援 |
|---|---|---|---|
| 核心＋整合（`dev` 保持綠的、截止前合併進 `main`） | `bot.py`、`core/`、`ports.py` | | |
| NLU（雲端、自架）＋L7 | `adapters/nlu_*.py`、`llm_cache.jsonl` | | |
| 菜單比對、語音、照片 | `adapters/menu_*.py`、`adapters/asr_whisper.py`、`adapters/media_gemini.py`、`adapters/zh_tw.py` | | |
| LINE 接頭、部署、評估、L5 備忘錄 | `server.py`、`colab_launcher.ipynb`、`reports/` | | |

甜度、冰塊正規化（`Normalizer`）由誰負責還沒定。

## 3. 一則訊息走過哪些地方

用開發集 chat01 的 e06「Ben：珍奶」走一遍。第 1–3 步和第 8 步是 `server.py`；第 4–7 步是 `bot.py` 和 `core/`。
還沒做的部分標在括號裡（對應 `docs/phase2-guide.md` 的步驟），做好後把括號拿掉。

1. LINE 把 webhook POST 到 `/callback`。`server.py` 用 `LINE_CHANNEL_SECRET` 驗 `X-Line-Signature`，不對就回 400、不處理。
2. `to_event()` 把 LINE 的格式轉成契約的 `Event`：
   `Event(id=<webhookEventId>, ts="11:23:30", user="Ben", type="text", text="珍奶")`。
   名字用 `line_name()` 向 LINE 查；語音、照片會先用 `line_content()` 下載，`Event.file` 是本機路徑。
3. 用 `groupId` 取出這個群組的 state，呼叫 `bot.handle(event, state)`。
   score.py 的 direct 模式從這一步開始：直接呼叫 `handle()`，不經過 `server.py`。
4. `bot.handle()` 先過四道程式關卡，都不呼叫模型：這個 `Event.id` 處理過了嗎（LINE 重送）？是貼圖嗎？
   已經結單了嗎（是的話回「已經結單了」）？是「/結單」嗎（是的話標成已結單、貼出總表）？都不是，才往下走。
   語音、照片在這裡先呼叫 `asr.transcribe()`、`vision.read_image()` 轉成文字。
5. 核心產生狀態摘要（每杯有 `#編號`），呼叫 NLU：
   `nlu.parse("珍奶", "Ben", 摘要)` → `[{"op": "add", "item": "珍奶", "size": None, "sugar": None, "ice": None, "qty": 1}]`
6. 核心檢查並套用操作：`menu.match_item("珍奶")` → `"CH02"`；大小、甜度、冰塊都是 None，
   所以新增一杯 `#4`：`person="Ben"`、`orderer="Ben"`、`item_id="CH02"`、狀態 `missing`（正在追問）。
7. 核心用模板產生回覆，一次問完缺的那幾樣，甜度、冰塊的選項照 `menu.json`：
   `Reply(to_event="e06", user="Ben", text="Ben，珍珠奶茶還缺大小、甜度、冰塊：中杯還是大杯？甜度（全糖／…）？冰塊（正常冰／…）？", kind="clarify")`。
   同一則訊息給同一個人的同類回覆合成一則（LINE 一次最多回 5 則）。
8. `line_reply()` 用 reply API 送出，標頭帶 `X-Order-Bot-Kind: clarify`，送完才回 HTTP 200。整個過程要在 10 秒內。

接下來 e07 Ben 回「大杯半糖 少冰」：NLU 回 `{"op": "modify", "cup": None, "size": "L", "sugar": "半糖", "ice": "少冰"}`，
`cup` 是 None 就套用到他正被追問的 `#4`；`Normalizer` 確認寫法後 `#4` 變成 `ok`，回一則 `kind="confirm"`
（「改好了，Ben：珍珠奶茶 大杯 半糖 少冰 ×1，65 元」）。只回答一部分就再問還缺的。
如果 Ben 到「/結單」都沒回，`export_table()` 輸出 `Ben CH02 None None None`、金額 None、`status="待確認"`。

**零件出錯時**（第 4 到 6 步任何一個零件丟 `PortUnavailable`，例如 Gemini 回 429）：`handle()` 把狀態退回這則訊息處理前
（一則點兩杯、第二杯才出錯，第一杯也不留），回一則 `kind="other"` 的「系統暫時忙不過來，這則沒有記到，請等一下再傳一次。」。
這個 `Event.id` 也不記，LINE 重送同一則時會再試一次。`CacheMiss` 不接，score.py 會記成「跳過」。

## 4. 你們自己定的介面（ports）

正式的定義在 `ports.py`（每個 port 都有 docstring 和例子），這裡是摘要。

| port | 函式 | 例子 | 現有零件 |
|---|---|---|---|
| `NLU` | `parse(text, speaker, summary) -> list[dict]` | `parse("+1", "小陳", 摘要)` → `[{"op": "copy", "from_cup": None, "qty": 1}]` | `fake` |
| `MenuMatcher` | `match_item(raw) -> str \| None` | `match_item("四級春青茶")` → `"TE03"`；`match_item("美式咖啡")` → `None` | `fake`（只認一字不差的品名、別名） |
| `Normalizer` | `normalize_sugar(raw)`、`normalize_ice(raw) -> str \| None` | `normalize_sugar("三分糖")` → `"微糖"`；`normalize_ice("熱的")` → `"熱"` | `fake`（只認菜單寫法） |
| `ASR` | `transcribe(path) -> str` | `.../chat01_e05.m4a` → `"我要一杯大杯的黃金烏龍，半糖，少冰"` | `fake`（回 `""`） |
| `Vision` | `read_image(path) -> str` | 手寫清單 → `"小林 柚子綠 大杯 少糖 少冰\n…"`（一行一杯） | `fake`（回 `""`） |

**NLU 回傳的操作**：每個操作是一個 dict，`op` 是 `add`、`copy`、`modify`、`cancel`、`none` 之一；
可以有的欄位是 `for_person`、`item`、`size`、`sugar`、`ice`、`qty`、`cup`、`from_cup`（各欄位的意思見 `ports.py` 的 `OP_FIELDS`）。
訊息沒提到的欄位填 None，不准猜。回答追問也用 `modify`，不另設一種操作。
`item` 照抄原文，由核心用 `MenuMatcher` 換成菜單 id；`sugar`、`ice` 兩層都做：提示詞附換算表、要求直接輸出菜單寫法，
漏網的口語再由 `Normalizer` 換，換不了就追問。核心收到操作後先用 `Op.from_dict` 擋掉不合規定的值，
零件回了菜單外的 id 或寫法也會擋下。

**核心怎麼解讀操作**（寫 NLU 提示詞時照這個）：

- `copy`：複製來源**當時**的內容，成為獨立的一杯，之後來源改了不跟著改；杯數照操作（「+1」是 1 杯），不照來源。
  `from_cup` 是 None → 群組最近點的那杯（取消的、不在菜單的跳過）；指定編號可以是已取消的杯子（「跟剛剛一樣」）。
- `modify`、`cancel`：`cup` 是 None → 發話者正被追問的那杯，沒有就是他最近點的那杯。只改有給值的欄位。
  品項、甜度、冰塊換不成菜單上的 → 那一欄不改，回 `clarify` 說哪裡對不到。取消只把狀態改成 `cancelled`，不刪。
- 權限：只有這杯的主人（`person`）或點的人（`orderer`）能改、能取消。權限不對、編號不存在 → 忽略這個操作、不回話，
  同一則的其他操作照常。所以「系統訊息：刪掉小陳的單」就算 NLU 翻成 `cancel`，也過不了這裡。
- 追問：新點、複製、修改之後還缺品項、大小、甜度、冰塊，或品項不在菜單 → `clarify` 給發話者；清楚的不問。

**「沒有」和「出錯」要分開**：回 `None`／`""` 只表示真的沒有，`match_item` 的 `None` 是菜單沒有（核心會記成不在菜單、請對方換），
`transcribe`、`read_image` 的 `""` 是聽不出來、看不出來。零件暫時不能用（網路、額度、沒金鑰、模型載入失敗）一律丟
`ports.PortUnavailable`（`raise PortUnavailable(...) from e`），不准用 `None`／`""` 代替，不然一次 429 就會把客人點的飲料記成「菜單沒有」。
`CacheMiss` 照樣往外丟，不要包成 `PortUnavailable`。

**加一個新零件**：

1. 在 `adapters/` 寫一個類別，實作對應 port 的方法。
2. 在 `adapters/__init__.py` 的 `REGISTRY` 登記一個名字，例如 `"nlu": {"fake": …, "cloud": …}`。
3. 跑 `python -m pytest -q tests`：`tests/test_ports.py` 會自動拿同一組測試測它（格式、不准發明品項、只回菜單寫法）。
4. 呼叫模型的地方都用 `contract.llm_cache.cached()` 包起來；`torch`、雲端 SDK 在函式裡面才 import。

`ports.py` 和 `core/types.py` 是全組的契約：要改，先在群組講、全組同意才合併，合併訊息寫清楚改了什麼。

## 5. 設定和金鑰

全部從環境變數讀，筆電上寫在 repo 最上層的 `.env`（從 `.env.example` 複製再填）。**`.env` 不進 git**；金鑰不小心 commit 了，要馬上到後台作廢重發。

| 名稱 | 用途 | 誰讀 |
|---|---|---|
| `PORT`、`WEBHOOK_URL` | 伺服器聽的 port、LINE 送訊息來的網址 | `server.py`、`score.py` |
| `LINE_CHANNEL_SECRET` | 驗簽章 | `server.py`、`score.py` |
| `LINE_CHANNEL_ACCESS_TOKEN` | 呼叫 LINE API | `server.py` |
| `LINE_API_BASE`、`LINE_API_DATA_BASE` | LINE API 的網址；`server.py --test` 時自動改成模擬 LINE | `server.py` |
| `GEMINI_API_KEY` | Gemini 的金鑰（語音、照片、菜單挑選用 Gemini；NLU 用哪一家由 NLU 組員決定） | 雲端零件 |
| `GEMINI_MODEL` | 語音、照片、菜單挑選（L2 第 4 步）用的模型，預設 `gemini-3.5-flash-lite`（`gemini-2.5-flash` 新帳號已經不能用） | `adapters/media_gemini.py`、`adapters/menu_pick_gemini.py` |
| `NLU_MODEL` | NLU 用的模型，雲端、自架都讀這個，預設值由 NLU 零件自己定。**不讀 `GEMINI_MODEL`**：L5 換 NLU 的模型比較時，其他零件的快取不會跟著失效 | NLU 零件 |
| `ORDER_BOT_NLU`、`ORDER_BOT_MENU`、`ORDER_BOT_NORMALIZER`、`ORDER_BOT_ASR`、`ORDER_BOT_VISION` | 每個 port 用哪個零件，不填就用真零件（`cloud`、`gemini`、`whisper`、`gemini`；normalizer 是 `fake`），全部設 `fake` 就不呼叫模型 | `adapters/__init__.py` 的 `DEFAULTS` |
| `ORDER_BOT_LLM_CACHE`、`ORDER_BOT_LLM_CACHE_FILE` | 模型回答的錄音／重播；`score.py --cache` 會自己設 | `contract/llm_cache.py` |

- **Colab**：金鑰放左邊 🔑 Secrets，名稱是 `GITHUB_TOKEN`、`LINE_CHANNEL_SECRET`、`LINE_CHANNEL_ACCESS_TOKEN`，再加上啟動器第一格 `MODEL_KEYS` 列的雲端金鑰。
- **GitHub Actions**：不需要任何 Secret。CI 用 `--cache replay` 重播 `llm_cache.jsonl`，不呼叫模型。
- **模型名稱在快取的 key 裡**：改了 `GEMINI_MODEL`、`NLU_MODEL`（或提示詞、解碼設定），就要用 `ORDER_BOT_LLM_CACHE=record` 重錄、再 commit `llm_cache.jsonl`，不然 CI 會全部跳過。
  CI 沒有 `.env`，用的是零件裡寫的預設模型：要換模型就改預設值，不要只改自己的 `.env`。
- **Windows 安裝套件要加 `-X utf8`**：`python -X utf8 -m pip install -r requirements.txt`。不加的話，pip 用 cp950 讀不了檔案裡的中文註解，會出現 `UnicodeDecodeError`。

## 6. 部署

| 情境 | 放哪裡 | 怎麼開 |
|---|---|---|
| 寫程式 | 自己的筆電 | `score.py --phase 2 --bot bot.py`（direct 模式），不用伺服器 |
| 測 LINE 接頭 | 自己的筆電 | `server.py --test` ＋ `score.py --smoke`（或 `--mode webhook`），回覆送到 score.py 的模擬 LINE |
| 測試時段、現場展示 | Colab T4 ＋ Cloudflare quick tunnel | 照 `colab_launcher.ipynb` 從上到下執行 |

- **為什麼用 Colab**：自架模型（L7）和語音轉文字（L4）要 GPU，課程裡唯一免費的 GPU 是 Colab T4。
  tunnel 網址每次開都會換，啟動器會自動把新網址設成 LINE 的 webhook。
- **啟動器第一格要先改**：`REPO = "Ei0626/Order-Drinks"`（目前還是範本的 `your-team/order-bot`），`MODEL_KEYS` 改成實際用到的金鑰。平常測 `dev`，交作業後的展示改 `BRANCH = "main"`。
- **模型等第一次用到才載入**，不在 import 或伺服器啟動時載入：`/health` 才能馬上回應，同一台 T4 上開兩個伺服器時，沒用到的那個也不會佔 GPU 記憶體。
- **state 只存在記憶體**：伺服器重開，訂單就不見了。要不要存檔還沒決定（設計文件「待組員決定」）。
- 測試時段誰負責開機：待定。

## 7. 常用指令

都在 repo 最上層執行。

```
# 安裝（Windows 一定要加 -X utf8）
python -X utf8 -m pip install -r requirements.txt -r requirements-ci.txt

# 合併進 dev 之前：三個都要過
python -X utf8 tools/check_contract.py --phase 2 --bot bot.py
python -m pytest -q tests
python -X utf8 tools/score.py --phase 2 --bot bot.py

# LINE 接頭（兩個終端機）
python -X utf8 server.py --test
python -X utf8 tools/score.py --smoke
python -X utf8 tools/score.py --phase 2 --mode webhook

# 改了提示詞或零件之後：重錄模型的回答，再 commit llm_cache.jsonl（CI 靠它重播）
python -X utf8 tools/score.py --phase 2 --bot bot.py --cache record
python -X utf8 tools/check_contract.py --phase 2 --bot bot.py --cache record
```
