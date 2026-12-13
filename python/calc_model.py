import time

import numpy as np
import onnxruntime as ort

MEAN, STD = 0.1307, 0.3081   # same as transforms.Normalize in training
CLASSES = [str(i) for i in range(10)] + ["+", "-", "×", "÷", "="]


class CalcModel:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def predict(self, chars):
        """chars: list of 784-value lists (0~1, white on black, 28x28 row-major).
        Classifies the whole expression in one batch."""
        x = np.asarray(chars, dtype=np.float32).reshape(-1, 1, 28, 28)
        x = (x - MEAN) / STD
        t0 = time.perf_counter()
        logits = self.sess.run(None, {"input": x})[0]
        ms = (time.perf_counter() - t0) * 1000
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        idx = p.argmax(axis=1)
        return [CLASSES[i] for i in idx], p, ms
