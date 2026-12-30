"""番茄葉片病害辨識系統（第 6 組）— Streamlit 網頁介面，部署於 Streamlit Community Cloud。

模型：MobileNetV2 遷移學習（不使用資料增強，seed 43）。
模型檔 model.keras 需與本檔放在同一個資料夾（GitHub 儲存庫根目錄）。
"""
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.cm as cm

IMG_SIZE = 128
CLASSES_ZH = ["細菌性斑點病", "早疫病", "晚疫病", "健康"]
CONF_THRESHOLD = 0.6
ADVICE = {
    0: "移除病葉、避免葉面澆水，必要時使用含銅藥劑，並請諮詢農業改良場。",
    1: "清除下位病葉、加強通風與輪作，可依植物保護手冊選用登記藥劑。",
    2: "擴散快，請立即隔離病株、降低田間濕度，並儘速諮詢農業專家。",
    3: "葉片看起來健康，請持續觀察。",
}

st.set_page_config(page_title="番茄葉片病害辨識系統", page_icon="🍅", layout="wide")


@st.cache_resource
def load_models():
    model = keras.models.load_model("model.keras")
    last_conv = None
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                last_conv = layer.name
                break
        except Exception:
            continue
    grad_model = keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])
    return model, grad_model


def preprocess(img):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.array(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)


def predict(arr, grad_model):
    x = tf.convert_to_tensor(arr[None].astype(np.float32) / 127.5 - 1.0)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        idx = int(tf.argmax(preds[0]))
        score = preds[:, idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy().squeeze()
    heat = cm.jet(cam)[..., :3] * 255
    overlay = np.clip(0.6 * arr + 0.4 * heat, 0, 255).astype(np.uint8)
    return preds.numpy()[0], overlay


st.title("🍅 番茄葉片病害辨識系統")
st.caption("國立屏東科技大學資訊管理系　人工智慧期末專題　第 6 組｜模型：MobileNetV2 遷移學習")
st.info("本系統只辨識四類：細菌性斑點病、早疫病、晚疫病、健康。模型以實驗室影像訓練，田間照片結果僅供參考，不能取代專業診斷。")

uploaded = st.file_uploader("上傳一張番茄葉片照片（請拍單片葉子，盡量讓葉子佔滿畫面）", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    _, grad_model = load_models()
    img = Image.open(uploaded)
    arr = preprocess(img)
    with st.spinner("辨識中…"):
        probs, overlay = predict(arr, grad_model)
    top = int(probs.argmax())

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("上傳的照片")
        st.image(img)
    with col2:
        st.subheader("Grad-CAM 熱圖")
        st.image(overlay, caption="紅色區域是模型判斷時最關注的位置")
    with col3:
        st.subheader("病害機率")
        for i in np.argsort(-probs):
            st.write(f"{CLASSES_ZH[i]}：{probs[i]:.1%}")
            st.progress(float(probs[i]))

    st.subheader(f"判斷結果：{CLASSES_ZH[top]}（信心 {probs[top]:.1%}）")
    if probs[top] < CONF_THRESHOLD:
        st.warning("⚠ 模型信心不足，照片可能與訓練資料差異大，或不屬於本系統的四類病害。建議重拍單片葉子，或請專家確認。")
    st.success(f"建議：{ADVICE[top]}")
