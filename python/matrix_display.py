"""8x13 LED matrix: 5x7 font + a background thread that scrolls long text.

The expression is drawn dim and the answer bright, e.g. "12+3=" dim, "15" bright.
"""
import threading
import time

import numpy as np

FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "-": ["000", "000", "000", "111", "000", "000", "000"],
    "×": ["00000", "10001", "01010", "00100", "01010", "10001", "00000"],
    "÷": ["00000", "00100", "00000", "11111", "00000", "00100", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    ".": ["0", "0", "0", "0", "0", "0", "1"],
    "?": ["01110", "10001", "00001", "00010", "00100", "00000", "00100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "r": ["0000", "0000", "1011", "1100", "1000", "1000", "1000"],
}

ROWS, COLS = 8, 13
BRIGHT, DIM = 7, 2       # sketch uses 3-bit grayscale (0~7)
STEP_S = 0.09            # scroll speed: seconds per column


def render(parts):
    """parts: list of (text, brightness) -> bitmap (8, W)."""
    cols = []
    for text, level in parts:
        for ch in text:
            glyph = FONT.get(ch, FONT["?"])
            for c in range(len(glyph[0])):
                col = np.zeros(ROWS, np.uint8)
                for r in range(7):
                    if glyph[r][c] == "1":
                        col[r] = level
                cols.append(col)
            cols.append(np.zeros(ROWS, np.uint8))     # 1 blank column between chars
    if not cols:
        return np.zeros((ROWS, 0), np.uint8)
    return np.stack(cols[:-1], axis=1)


class MatrixScroller:
    """Keeps sending frames to the MCU. Text that fits is shown still, longer text scrolls in a loop."""

    def __init__(self, send):
        self.send = send                 # function(frame 8x13 uint8)
        self.bitmap = np.zeros((ROWS, 0), np.uint8)
        self.version = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def show(self, parts):
        with self.lock:
            self.bitmap = render(parts)
            self.version += 1

    def clear(self):
        self.show([])

    def _run(self):
        seen = -1
        while True:
            with self.lock:
                bmp, ver = self.bitmap, self.version
            w = bmp.shape[1]
            if w <= COLS:
                if ver != seen:                       # still image: send once
                    frame = np.zeros((ROWS, COLS), np.uint8)
                    left = (COLS - w) // 2
                    frame[:, left:left + w] = bmp
                    self.send(frame)
                    seen = ver
                time.sleep(0.05)
                continue
            # scroll: text enters from the right and leaves on the left
            strip = np.concatenate([np.zeros((ROWS, COLS), np.uint8), bmp,
                                    np.zeros((ROWS, 4), np.uint8)], axis=1)
            for x in range(strip.shape[1] - COLS + 1):
                if self.version != ver:
                    break
                self.send(strip[:, x:x + COLS].copy())
                time.sleep(STEP_S)
            seen = ver
