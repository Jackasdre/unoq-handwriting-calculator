# UNO Q 手寫計算機（Edge AI on Arduino UNO Q）

在手機或電腦的網頁上寫出一整條算式，例如 `12+3×4=`，Arduino UNO Q 會在**本地**辨識每個字元、算出答案，再把結果捲動顯示在板載的 **8×13 LED 矩陣**上。不需要任何外接零件，資料也不上雲。

## 系統架構

```
瀏覽器（寬畫布手寫整條算式）
   │  1. 字元切割：x 範圍重疊的筆畫歸為同一個字（「=」「÷」「+」不會被拆開），由左到右排序
   │  2. 每個字元：裁切 → 縮放 20×20 → 置中 28×28（與 MNIST 相同）
   ▼  HTTP POST /calc（整條算式一次送出）
UNO Q Linux 端（Qualcomm QRB2210, Debian）
   │  ONNX Runtime 批次推論（15 類 CNN）→ 安全的算式解析（不用 eval，支援先乘除後加減、負號、分數精確運算）
   ▼  Bridge.call("draw", frame)，背景執行緒負責捲動
UNO Q MCU 端（STM32U585）
      Arduino_LED_Matrix：算式暗、答案亮，過長的內容自動捲動
```

## 模型與資料

- **15 類**：數字 `0–9` ＋ 運算符號 `+ − × ÷ =`
- **數字**：MNIST
- **運算符號**：沒有現成資料集，所以用 `training/symbols.py` 合成手寫筆跡：隨機改變大小、筆寬、角度、線條抖動，以及「=」「÷」的間距，再經過和網頁**完全相同**的前處理，讓訓練資料和板子實際收到的影像一致
- **真實資料回饋**：網頁上每個字元都可以手動改正，改正的字元會存到板子上的 `data/samples.jsonl`，之後用 `train.py --extra` 加進訓練（真實樣本 ×20 並加上資料增強）
- 架構：Conv(1→32) → Pool → Conv(32→64) → Pool → FC(3136→128) → Dropout → FC(128→15)，匯出 ONNX 時用動態 batch，一條算式一次推論完

## 成果

| 項目 | 結果 |
|---|---|
| 測試集準確率（數字，MNIST 10,000 張） | 99.30% |
| 測試集準確率（運算符號，合成資料） | 100% |
| PyTorch vs ONNX 輸出差異 | 最大 2.9×10⁻⁶ |
| 模擬端到端測試 | `12+3×4=24`、`56÷8-9=-2`、`7×6=42`、`90÷0` 顯示錯誤，全部正確 |
| UNO Q 推論時間（7 個字元一次批次推論） | 約 7 ms（網頁來回約 45 ms） |

## 檔案說明

```
app.yaml                  App Lab 設定（使用 web_ui brick）
assets/index.html         手寫網頁：筆畫記錄、字元切割、前處理、改正介面
python/main.py            Linux 端主程式：API、推論、計算、LED 顯示、儲存改正樣本
python/calc_model.py      ONNX Runtime 批次推論
python/expr.py            算式解析與計算（附單元測試：python expr.py）
python/matrix_display.py  5×7 字型與 LED 捲動顯示
python/calc_cnn.onnx      訓練好的模型
sketch/sketch.ino         MCU 端：接收畫面並顯示在 LED 矩陣
training/symbols.py       運算符號手寫筆跡合成器
training/train.py         訓練與匯出 ONNX
training/train_colab.ipynb  Colab 訓練筆記本
```

## 執行方式

1. 將整個資料夾放到 UNO Q 的 `~/ArduinoApps/` 下
2. 在 Arduino App Lab 的 My Apps 開啟 **Handwriting Calculator**，按 Run
3. 用同網路的瀏覽器開啟 `http://<板子IP>:7000`，寫一條算式，字和字之間留一點空隙

## 限制

- 字元靠筆畫的水平位置切割，所以字和字如果重疊太多會被當成同一個字
- 不支援括號與小數點輸入（答案可以是小數）
