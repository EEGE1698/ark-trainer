# garrison — 衛戍協議自動操作框架

目標：每回合「截圖 → 判斷 → 買／刷新／升級／部署」3 秒內完成。
AI 不在每回合迴圈裡，只在局間改 `policy.py` 與 `config/*.json`。

## 環境

- Windows 10、Python 3.14、MuMu 12 模擬器（1280×720，實例 0）
- 安裝依賴：

```bat
pip install numpy opencv-python-headless onnxruntime rapidocr-onnxruntime
```

全部模組常駐記憶體 < 300 MB，無 torch。

## 目錄

```
garrison/
├── garrison/
│   ├── __init__.py
│   ├── common.py      設定載入、ROI 裁剪、計時
│   ├── capture.py     截圖：MuMu external renderer 優先，adb 備援（< 30 ms）
│   ├── touch.py       觸控：maatouch 優先，adb input 備援（tap / drag / long_press / batch）
│   ├── match.py       模板比對 find / find_all（TM_CCOEFF_NORMED，< 10 ms）
│   ├── ocr.py         繁中 rec 辨識 read / read_number（數字有模板快速通道）
│   ├── screen.py      畫面判斷 which()：規則表 JSON 驅動（< 50 ms）
│   ├── shop.py        休整期解析 parse_shop()（< 300 ms，讀不到給 None 不猜）
│   ├── tiles.py       格子→螢幕座標透視投影（移植自 Arknights-Tile-Pos）
│   ├── policy.py      ★ 你改的決策表：decide(state) -> list[action]
│   ├── runner.py      主迴圈＋安全鎖＋回合記錄
│   └── config/
│       ├── settings.json       路徑類設定（MuMu / MAA / levels.json）
│       ├── screen_rules.json   ★ 畫面判斷規則（你改）
│       └── shop_layout.json    ★ 商店各欄位 ROI 座標（你量好填入）
├── templates/         放模板小圖（星級、鎖頭、戰鬥圖示……）
└── logs/              每回合記錄：縮圖 JPG + JSON
```

## 你需要補的東西（依序）

1. **`config/shop_layout.json`**：把休整期截圖標好的 ROI 座標填進去
   （round / funds / life / level / 各商店格 / 按鈕中心點）。
2. **`config/screen_rules.json`**：各畫面的判定規則（哪個 ROI 出現什麼字／圖）。
3. **`templates/`**：截小圖存進去，給 screen.py / shop.py 比對用。
4. **衛戍協議地圖資料**：照 `tiles.py` docstring 的格式整理成 levels.json，
   路徑填進 `settings.json` 的 `levels_json`。
5. **`policy.py`**：你的買／刷／升級／部署決策。

## 使用

```bat
cd C:\Users\User\projects\ark-trainer

REM 離線測試：拿一張截圖跑各模組（每個都會印耗時）
python -m garrison.capture --save test.png
python -m garrison.screen --shot test.png
python -m garrison.shop --shot test.png
python -m garrison.ocr --shot test.png --rois 100,50,120,40;400,50,120,40 --numbers
python -m garrison.tiles --level <關卡id> --r 2 --c 4 --overlay test.png tiles_check.png
python -m garrison.match --shot test.png --template templates\xxx.png --roi 0,0,640,360

REM 乾跑：讀真實畫面、印出會做的動作，但不點
python -m garrison.runner --dry-run --level-id <關卡id>

REM 正式跑
python -m garrison.runner --level-id <關卡id>
```

## 安全機制（內建，不用改）

- 任何一步讀不到就停在原地重拍，不亂點。
- 畫面出現「源石」「購買」「確認支付」字樣的對話框一律不點。
- 連續 10 次 unknown 畫面自動降速到 2 秒一圈。
- 每回合存 `logs/<局號>/<回合>.json`＋640×360 縮圖，供事後檢討。

## 致謝

- 格子投影演算法：[Arknights-Tile-Pos](https://github.com/yuanyan3060/Arknights-Tile-Pos)
- 截圖／觸控／OCR 思路參考：[MaaAssistantArknights](https://github.com/MaaAssistantArknights/MaaAssistantArknights)
