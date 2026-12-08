# ark-trainer（garrison）

### 明日方舟「衛戍協議」自動操作框架：截圖、辨識、判斷、點擊，每回合 3 秒內做完

![python](https://img.shields.io/badge/Python-3-3776ab) ![emulator](https://img.shields.io/badge/emulator-MuMu%2012-555) ![ai](https://img.shields.io/badge/AI%20in%20the%20loop-no-2ea44f)

**[設計](#設計)** · **[系統需求](#系統需求)** · **[使用](#使用)** · **[已知限制](#已知限制)** · **[文件](#文件)**

---

## 設計

衛戍協議每回合要看商店、買、刷新、升級、部署，重複又耗時；自動化腳本一旦誤點「購買」「確認支付」，就會花到錢。所以每回合走「截圖 → 判斷畫面 → 讀商店與數字 → 決策 → 點擊」，全程只靠模板比對與離線 OCR，不用 torch，也不在迴圈裡呼叫任何 AI，每回合 3 秒內做完。決策放在你自己寫的 `policy.py`，局與局之間才調整它和設定檔。

| 模組 | 做什麼 |
|---|---|
| `capture.py` | 截圖：優先用 MuMu 的外部渲染，adb 當備援 |
| `touch.py` | 觸控：優先用 maatouch，adb input 當備援（點擊、拖曳、長按） |
| `match.py` | 模板比對 |
| `ocr.py` | 繁體中文 OCR，數字有模板快速通道 |
| `screen.py` | 用 `rules.json` 的規則表判斷現在是哪個畫面 |
| `shop.py` | 解析休整期商店；讀不到就回 `None`，不猜 |
| `tiles.py` | 格子座標轉螢幕座標的透視投影（演算法移植自 Arknights-Tile-Pos） |
| `policy.py` | **你寫的決策表** `decide(state) -> 動作清單` |
| `runner.py` | 主迴圈、安全鎖、每回合紀錄（縮圖加 JSON） |

誤點會花錢、讀不準就亂點，所以內建這些安全機制：

- **誤點花錢** — 畫面上出現「源石」「購買」「確認支付」字樣的對話框，一律不點（字樣在 `safety.json`，可以調；`screen.py` 的 `has_forbidden_purchase_dialog`，`runner.py` 每回合先檢查）。
- **讀不準就亂點** — 讀不到、判斷成未知畫面、彈窗或結束畫面時，這一輪不動作；商店讀不到就回 `None`，不猜。
- **還沒寫決策就開跑** — `policy.py` 預設回傳空清單，也就是你沒寫決策之前，程式什麼都不會點。
- **出錯停不下來** — 連續出錯超過上限（預設 20 次，環境變數 `GARRISON_MAX_CONSECUTIVE_ERRORS`）就停。
- **事後無法檢討** — 每回合存縮圖與 JSON 紀錄（`runner.py`）。

## 系統需求

| 項目 | 需求 | 備註 |
|---|---|---|
| 作業系統 | Windows 10 | 作者的環境；`capture.py` 預設的 MuMu 路徑是 Windows 路徑 |
| Python | 3 | 作者用 3.14；程式裡沒有標最低版本 |
| Python 套件 | `numpy`、`opencv-python-headless`、`onnxruntime`、`rapidocr` | 程式用 `from rapidocr import RapidOCR`；沒有 torch；早期文件記載所有模組常駐記憶體 < 300 MB |
| 模擬器 | MuMu 模擬器 12，解析度 1280×720 | 預設連 `127.0.0.1:16384`（實例 0），路徑與位址可用環境變數改 |
| adb | 要在 `PATH` 裡 | 找不到會直接報錯 |
| maatouch | 選用 | 沒有就退回 adb input |

可用環境變數調整：`GARRISON_ADB_SERIAL`、`GARRISON_ADB_EXE`、`GARRISON_MUMU_HOME`、`GARRISON_MAATOUCH_REMOTE`、`GARRISON_RULES`、`GARRISON_SAFETY`、`GARRISON_SHOP_LAYOUT`、`GARRISON_LOG_ROOT`、`GARRISON_MAX_CONSECUTIVE_ERRORS`。

## 使用

```bat
pip install numpy opencv-python-headless onnxruntime rapidocr

REM 離線：拿一張截圖跑各模組，每個都會印耗時
python -m garrison.capture --image test.png
python -m garrison.screen --image test.png
python -m garrison.shop --image test.png
python -m garrison.ocr --image test.png --roi 100,50,120,40 --number
python -m garrison.match --image test.png --template templates\xxx.png

REM 乾跑：讀真實畫面、印出會做的動作，但不點
python -m garrison.runner --dry-run

REM 只跑一輪／從截圖跑一輪／正式跑
python -m garrison.runner --once
python -m garrison.runner --image test.png
python -m garrison.runner
```

## 已知限制

- **附的是骨架，不是現成的機器人。** 商店各欄位的座標（`shop_layout.json` 的 `shop_slots` 是空的）、模板小圖（`templates/` 是空的）、關卡地圖資料（`levels.json` 只有範例）和決策表（`policy.py`）都要自己補。
- 遊戲自動化在多數遊戲的條款裡都站不住腳，帳號安全沒有保證，風險自己評估。
- 沒有在公開的環境驗證過完整流程；各模組可以用截圖離線測試。

## 文件

| 想知道 | 看這份 |
|---|---|
| 早期版本的說明與使用範例（目錄結構與現在不同，設定檔現在直接放在 `garrison/` 底下） | [docs/garrison-README.md](docs/garrison-README.md) |
| 打包過的版本 | [`releases/`](releases) |
