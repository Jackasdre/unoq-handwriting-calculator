"""Synthetic handwritten operator generator: + - × ÷ =

The web page draws strokes on a canvas with a round pen, crops each character
by its bounding box, scales the longer side to 20 px and centers it in 28x28
(the same steps as MNIST).  Here we "write" operators the same way:
random stroke lengths / angles / wobble / pen width, then run the exact same
crop -> 20x20 -> 28x28 pipeline, so the training images look like what the
board will receive from the browser.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw

# class index 0-9 are digits, 10-14 are operators
OPS = ["+", "-", "×", "÷", "="]
CLASSES = [str(i) for i in range(10)] + OPS
NUM_CLASSES = len(CLASSES)

CANVAS = 320  # working canvas, similar scale to one character on the web pad


def _wobbly_line(p0, p1, rng, n=8, wobble=0.03):
    """A slightly curved, shaky line from p0 to p1 (list of points)."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0) + 1e-6
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length      # normal direction
    bend = rng.uniform(-1, 1) * wobble * length             # overall bow
    pts = []
    for i in range(n + 1):
        t = i / n
        off = bend * math.sin(math.pi * t) + rng.gauss(0, wobble * 0.15 * length)
        pts.append((x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off))
    return pts


def _rot(p, c, ang):
    x, y = p[0] - c[0], p[1] - c[1]
    ca, sa = math.cos(ang), math.sin(ang)
    return (c[0] + x * ca - y * sa, c[1] + x * sa + y * ca)


def _strokes(op, rng, pen):
    """Return (list of polylines, list of dots) for one operator, in canvas coords."""
    c = (CANVAS / 2, CANVAS / 2)
    size = rng.uniform(70, 200)           # how big the person writes it
    j = lambda s=0.08: rng.uniform(-s, s) * size   # small positional jitter
    lines, dots = [], []
    if op == "-":
        w = size * rng.uniform(0.6, 1.1)
        lines.append(((c[0] - w / 2 + j(), c[1] + j()), (c[0] + w / 2 + j(), c[1] + j())))
    elif op == "=":
        w = size * rng.uniform(0.6, 1.1)
        gap = max(size * rng.uniform(0.2, 0.45), pen * rng.uniform(1.6, 2.4))
        for dy in (-gap / 2, gap / 2):
            lines.append(((c[0] - w / 2 + j(), c[1] + dy + j(0.04)),
                          (c[0] + w / 2 + j(), c[1] + dy + j(0.04))))
    elif op == "+":
        h = size * rng.uniform(0.7, 1.0)
        w = h * rng.uniform(0.75, 1.25)
        cx, cy = c[0] + j(0.1), c[1] + j(0.1)   # crossing point not always centered
        lines.append(((c[0] - w / 2, cy + j(0.05)), (c[0] + w / 2, cy + j(0.05))))
        lines.append(((cx + j(0.05), c[1] - h / 2), (cx + j(0.05), c[1] + h / 2)))
    elif op == "×":
        h = size * rng.uniform(0.6, 0.95)
        w = h * rng.uniform(0.75, 1.25)
        lines.append(((c[0] - w / 2 + j(), c[1] - h / 2 + j()), (c[0] + w / 2 + j(), c[1] + h / 2 + j())))
        lines.append(((c[0] + w / 2 + j(), c[1] - h / 2 + j()), (c[0] - w / 2 + j(), c[1] + h / 2 + j())))
    elif op == "÷":
        w = size * rng.uniform(0.6, 1.1)
        lines.append(((c[0] - w / 2 + j(), c[1] + j(0.04)), (c[0] + w / 2 + j(), c[1] + j(0.04))))
        gap = max(size * rng.uniform(0.22, 0.45), pen * rng.uniform(1.6, 2.4))
        for dy in (-gap, gap):
            dots.append((c[0] + j(0.12), c[1] + dy + j(0.05)))
    else:
        raise ValueError(op)

    # whole-symbol rotation / slant
    ang = math.radians(rng.uniform(-12, 12))
    lines = [(_rot(a, c, ang), _rot(b, c, ang)) for a, b in lines]
    dots = [_rot(d, c, ang) for d in dots]
    return lines, dots, size


def render_canvas(op, rng):
    """Draw one operator with a round pen, white on black, like the web pad."""
    img = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(img)
    pen = rng.uniform(14, 24)                      # web pad uses lineWidth 18
    lines, dots, size = _strokes(op, rng, pen)
    r = pen / 2
    for a, b in lines:
        pts = _wobbly_line(a, b, rng)
        d.line(pts, fill=255, width=int(round(pen)), joint="curve")
        for p in (pts[0], pts[-1]):                # round caps
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=255)
    for p in dots:
        dr = r * rng.uniform(0.9, 1.5)             # a dot is a short tap / tiny scribble
        d.ellipse([p[0] - dr, p[1] - dr, p[0] + dr, p[1] + dr], fill=255)
    return img


def to_mnist(img):
    """Same as toMnist() in the web page: bbox crop -> longer side 20 -> center in 28x28."""
    a = np.asarray(img)
    ys, xs = np.nonzero(a > 20)
    if len(xs) == 0:
        return np.zeros((28, 28), np.uint8)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    s = 20 / max(bw, bh)
    nw, nh = max(1, round(bw * s)), max(1, round(bh * s))
    crop = img.crop((x0, y0, x1, y1)).resize((nw, nh), Image.LANCZOS)
    out = Image.new("L", (28, 28), 0)
    out.paste(crop, ((28 - nw) // 2, (28 - nh) // 2))
    return np.asarray(out, dtype=np.uint8)


def make_operator_set(n_per_class, seed=0):
    """Returns X uint8 (N,28,28), y int64 (N,) with labels 10..14."""
    rng = random.Random(seed)
    X, y = [], []
    for k, op in enumerate(OPS):
        for _ in range(n_per_class):
            X.append(to_mnist(render_canvas(op, rng)))
            y.append(10 + k)
    return np.stack(X), np.array(y, dtype=np.int64)
