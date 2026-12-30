# 基於深度學習之番茄葉片病害辨識系統

國立屏東科技大學資訊管理系　人工智慧期末專題（第 6 組）
組員：盧慧敏（B11356012）、宋妮潔（B11356049）

上傳一張番茄葉片照片，系統會判斷四類（細菌性斑點病、早疫病、晚疫病、健康）的機率，並顯示 Grad-CAM 熱圖與防治建議；模型信心低於 60% 時會提醒使用者。

## 主要結果（PlantVillage 測試集 995 張，3 個隨機種子平均）

| 模型 | Accuracy | macro-F1 | 早疫病 Recall |
|---|---|---|---|
| HOG + SVM | 0.848 | 0.815 | 0.507 |
| 簡易 CNN（期中） | 0.917 | 0.896 | 0.687 |
| MobileNetV2 遷移學習 | 0.945 | 0.932 | 0.744 |
| MobileNetV2（不使用資料增強，最終模型） | 0.971 | 0.964 | 0.913 |

PlantDoc 田間照片（372 張）外部測試：最終模型 macro-F1 由 0.964 降至 0.260，田間照片結果僅供參考。

## 檔案說明

| 檔案 | 內容 |
|---|---|
| `AI_final_tomato.ipynb` | 完整實驗程式（資料下載、前處理、E1–E4 實驗、錯誤分析、Grad-CAM），含執行結果 |
| `streamlit_app.py` | 網頁系統（部署於 Streamlit Community Cloud） |
| `app.py` | Gradio 版網頁系統（本機或 Colab 執行用） |
| `model.keras` | 最終模型（MobileNetV2，不使用資料增強，seed 43） |
| `requirements.txt` | 網頁系統所需套件（Streamlit 版） |
| `requirements-gradio.txt` | Gradio 版所需套件 |
| `requirements-notebook.txt` | 實驗筆記本所需套件 |
| `figures/` | 混淆矩陣、Grad-CAM、田間測試、系統畫面 |

## 執行方式

**重現實驗：** 在 Google Colab 開啟 `AI_final_tomato.ipynb`，執行階段選 T4 GPU，選「全部執行」。資料會自動下載：

- PlantVillage：https://github.com/spMohanty/PlantVillage-Dataset （只下載番茄 4 類）
- PlantDoc：https://github.com/pratikkayal/PlantDoc-Dataset

**線上系統：** 【部署後填入 Streamlit 網址】

**本機執行系統：**

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 重現性

- 資料切分：分層抽樣 70／15／15，random_state = 42
- 模型訓練種子：42、43、44
- 執行環境：Google Colab（NVIDIA Tesla T4）、Python 3.13、TensorFlow 2.21.0

## 已知限制

- PlantVillage 為實驗室單一背景影像，模型在田間照片上的表現明顯下降。
- 資料集沒有葉片編號，無法依葉片個體切分。
- 系統只辨識四類，遇到其他病蟲害仍會輸出四類之一。
- 尚未進行使用者測試。
