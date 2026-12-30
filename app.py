"""番茄葉片病害辨識系統（第 6 組）— Gradio 網頁介面，部署於 Hugging Face Spaces。

模型：MobileNetV2 遷移學習（不使用資料增強，seed 43），測試集 macro-F1 0.967。
執行前請把訓練好的模型檔放在與本檔相同的資料夾，檔名 model.keras。
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.cm as cm
import gradio as gr

IMG_SIZE = 128
MODEL_PATH = os.environ.get("MODEL_PATH", "model.keras")
CLASSES_ZH = ["細菌性斑點病", "早疫病", "晚疫病", "健康"]
CONF_THRESHOLD = 0.6
ADVICE = {
    0: "細菌性斑點病：移除病葉、避免葉面澆水，必要時使用含銅藥劑，並請諮詢農業改良場。",
    1: "早疫病：清除下位病葉、加強通風與輪作，可依植物保護手冊選用登記藥劑。",
    2: "晚疫病：擴散快，請立即隔離病株、降低田間濕度，並儘速諮詢農業專家。",
    3: "葉片看起來健康，請持續觀察。",
}

model = keras.models.load_model(MODEL_PATH)


def find_last_conv(m):
    for layer in reversed(m.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("找不到卷積層")


grad_model = keras.Model(model.inputs, [model.get_layer(find_last_conv(model)).output, model.output])


def preprocess(img):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.array(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)


def grad_cam(arr):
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


def predict_leaf(img):
    if img is None:
        return {}, None, "請先上傳一張番茄葉片照片。"
    arr = preprocess(img)
    probs, overlay = grad_cam(arr)
    top = int(probs.argmax())
    msg = f"預測：{CLASSES_ZH[top]}（信心 {probs[top]:.1%}）\n{ADVICE[top]}"
    if probs[top] < CONF_THRESHOLD:
        msg = ("⚠ 模型信心不足，照片可能與訓練資料差異大，或不屬於本系統的四類病害。"
               "建議重拍單片葉子，或請專家確認。\n" + msg)
    msg += "\n\n本系統只辨識四類（細菌性斑點病、早疫病、晚疫病、健康），以實驗室影像訓練，田間照片結果僅供參考。"
    return {CLASSES_ZH[i]: float(probs[i]) for i in range(4)}, Image.fromarray(overlay), msg


examples_dir = "examples"
examples = ([[os.path.join(examples_dir, f)] for f in sorted(os.listdir(examples_dir))]
            if os.path.isdir(examples_dir) else None)

demo = gr.Interface(
    fn=predict_leaf,
    inputs=gr.Image(type="pil", label="上傳番茄葉片照片"),
    outputs=[
        gr.Label(num_top_classes=4, label="病害機率"),
        gr.Image(label="Grad-CAM：模型關注區域"),
        gr.Textbox(label="判斷結果與建議", lines=5),
    ],
    examples=examples,
    title="番茄葉片病害辨識系統（第 6 組）",
    description="請拍攝單片葉子、盡量讓葉子佔滿畫面。模型：MobileNetV2 遷移學習。本系統僅供參考，不能取代專業診斷。",
)

if __name__ == "__main__":
    demo.launch()
