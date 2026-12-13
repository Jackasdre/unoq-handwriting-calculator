# Linux side (Qualcomm MPU): serves the handwriting page, recognizes every symbol of the
# expression with the ONNX model, calculates the answer, and scrolls it on the LED matrix.
import json
import os
import threading

from arduino.app_utils import App, Bridge, Frame
from arduino.app_bricks.web_ui import WebUI

from calc_model import CLASSES, CalcModel
from expr import CalcError, evaluate, fmt
from matrix_display import BRIGHT, DIM, MatrixScroller

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "calc_cnn.onnx")
SAMPLE_DIR = os.path.join(HERE, "..", "data")              # corrected samples collected from the web page
SAMPLE_FILE = os.path.join(SAMPLE_DIR, "samples.jsonl")

model = CalcModel(MODEL_PATH)
ui = WebUI()
_file_lock = threading.Lock()


def send_frame(frame):
    try:
        Bridge.call("draw", Frame(frame).to_board_bytes())
    except Exception as e:
        print(f"[matrix] draw failed: {e}", flush=True)


matrix = MatrixScroller(send_frame)


def calc(payload: dict):
    chars = payload.get("chars", [])
    if not chars or len(chars) > 32 or any(len(c) != 784 for c in chars):
        return {"error": "格式錯誤：需要 1~32 個字元，每個 784 個像素"}
    labels, probs, ms = model.predict(chars)

    # the page may send corrected labels (user picked the right symbol from the dropdown)
    fixed = payload.get("labels")
    if isinstance(fixed, list) and len(fixed) == len(labels):
        labels = [f if f in CLASSES else l for f, l in zip(fixed, labels)]

    conf = [float(probs[i].max()) for i in range(len(labels))]
    text = "".join(labels)
    expr_text = text if text.endswith("=") else text + "="
    try:
        answer = fmt(evaluate(labels))
        matrix.show([(expr_text, DIM), (answer, BRIGHT)])
        result = {"answer": answer}
    except CalcError as e:
        matrix.show([(expr_text, DIM), ("Err", BRIGHT)])
        result = {"error": str(e)}
    print(f"{text} -> {result} infer={ms:.2f}ms min_conf={min(conf):.2f}", flush=True)
    return {"labels": labels, "conf": conf, "ms": ms, **result}


def clear():
    matrix.clear()
    return {"ok": True}


def save_sample(payload: dict):
    """Store a corrected character so the model can be fine-tuned with real handwriting later."""
    px, label = payload.get("pixels"), payload.get("label")
    if not isinstance(px, list) or len(px) != 784 or label not in CLASSES:
        return {"error": "bad sample"}
    row = {"label": label, "pixels": [round(float(v), 3) for v in px]}
    with _file_lock:
        os.makedirs(SAMPLE_DIR, exist_ok=True)
        with open(SAMPLE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(SAMPLE_FILE, encoding="utf-8") as f:
            n = sum(1 for _ in f)
    return {"ok": True, "count": n}


ui.expose_api(method="POST", path="/calc", function=calc)
ui.expose_api(method="POST", path="/clear", function=clear)
ui.expose_api(method="POST", path="/sample", function=save_sample)

print("Handwriting Calculator ready", flush=True)
App.run()
