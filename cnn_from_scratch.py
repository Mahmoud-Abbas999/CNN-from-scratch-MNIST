"""
CNN from Scratch on MNIST - the whole project in one Python file.

Neural Networks course project, idea 2: "CNN from scratch".
Team: Mahmoud Abbas (241017381), Moataz Ayman (241015922)

A convolutional neural network written by hand in NumPy (convolution, max pooling, ReLU,
dense layers, softmax cross-entropy, backpropagation and the Adam optimiser), checked with
gradient checking and two sanity checks, trained on MNIST, and shown in a desktop GUI.
No deep-learning framework is used anywhere.

How to run
    python cnn_from_scratch.py                 open the GUI (live demo)
    python cnn_from_scratch.py gradcheck       gradient checking (prints PASS/FAIL tables)
    python cnn_from_scratch.py sanity          loss-at-start and overfit-100-images checks
    python cnn_from_scratch.py train           train on MNIST from the command line (10 epochs)
    python cnn_from_scratch.py analyze         test-set analysis + charts in results/

Needs: numpy, pillow, matplotlib. tkinter comes with Python on Windows and macOS
(on Linux: sudo apt install python3-tk).

Contents of this file
    1. MNIST data
    2. Layers (forward and backward pass)          <- the network written by hand
    3. Model and Adam optimiser
    4. Training loops
    5. Gradient checking
    6. Sanity checks
    7. Command-line training
    8. Analysis and charts
    9. Drawing preprocessing
   10. GUI
   11. Entry point
"""
import argparse
import gzip
import json
import math
import os
import queue
import threading
import time
import urllib.request

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

try:  # the GUI needs tkinter; the command-line modes work without it
    import tkinter as tk
    from tkinter import font as tkfont
    from tkinter import messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from PIL import ImageTk
    HAVE_TK = True
except ImportError:
    class tk:  # placeholder so the GUI classes below can still be defined
        Canvas = Tk = object
    HAVE_TK = False

BASE = os.path.dirname(os.path.abspath(__file__))

# Colours shared by the GUI and the charts
BG, PANEL, INK, MUTED = "#f4f6fb", "#ffffff", "#0e1726", "#5b6170"
BLUE, LIGHT, NAVY, GREEN, RED, TRACK = "#257de0", "#9dc8f7", "#0e3d7e", "#2e8b57", "#c43b3b", "#e3e8f3"


def _cmap(name, colors):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


SEQ = _cmap("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = _cmap("div", ["#1b64be", "#84b9f3", "#efefef", "#f39a9a", "#c42f30"])


# ============================================================================================
# 1. MNIST data
# ============================================================================================
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _download(name, data_dir):
    path = os.path.join(data_dir, name)
    if os.path.exists(path):
        return path
    os.makedirs(data_dir, exist_ok=True)
    for base in MIRRORS:
        try:
            print(f"Downloading {name} from {base} ...")
            urllib.request.urlretrieve(base + name, path)
            return path
        except Exception as e:  # try the next mirror
            print(f"  failed ({e})")
    raise RuntimeError(f"Could not download {name}. Put the MNIST .gz files in {data_dir}")


def _read_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)


def load_mnist(data_dir=DATA_DIR):
    p = {k: _download(v, data_dir) for k, v in FILES.items()}
    x_train = _read_images(p["train_images"])
    y_train = _read_labels(p["train_labels"])
    x_test = _read_images(p["test_images"])
    y_test = _read_labels(p["test_labels"])
    return (x_train, y_train), (x_test, y_test)


def to_float(x):
    """uint8 (N,28,28) -> float32 (N,1,28,28) in [0, 1] (NCHW, used by our NumPy CNN)."""
    return (x.astype(np.float32) / 255.0)[:, None, :, :]


def split_validation(x, y, n_val=5000, seed=0):
    """Hold out the last n_val images (after a fixed shuffle) for validation."""
    idx = np.random.default_rng(seed).permutation(len(x))
    val, tr = idx[:n_val], idx[n_val:]
    return (x[tr], y[tr]), (x[val], y[val])


# ============================================================================================
# 2. Layers (forward and backward pass)
# ============================================================================================
# NETWORK-START
# ---------------------------------------------------------------------------
# im2col / col2im: turn convolution into one big matrix multiplication
# ---------------------------------------------------------------------------
def im2col(x, k, stride, pad):
    """
    x: (N, C, H, W) -> cols: (N*Ho*Wo, C*k*k)
    Each row holds one k x k receptive field (all channels), flattened.
    """
    N, C, H, W = x.shape
    Ho = (H + 2 * pad - k) // stride + 1
    Wo = (W + 2 * pad - k) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((N, C, k, k, Ho, Wo), dtype=x.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
    # -> (N, Ho, Wo, C, k, k) -> rows = output positions, cols = patch values
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, C * k * k), Ho, Wo


def col2im(cols, x_shape, k, stride, pad, Ho, Wo):
    """Inverse of im2col: overlapping patches are ADDED back (that is the chain rule)."""
    N, C, H, W = x_shape
    cols = cols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] += cols[:, :, i, j]
    return dxp[:, :, pad:pad + H, pad:pad + W]


# col2im used by Conv2D.backward. Gradient checking can swap in a broken version to show
# that the check catches bugs (see use_buggy_col2im below).
ACTIVE_COL2IM = col2im


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------
class Conv2D:
    def __init__(self, in_ch, out_ch, k=3, stride=1, pad=1, rng=None, dtype=np.float32):
        rng = rng or np.random.default_rng()
        fan_in = in_ch * k * k
        # He initialisation (good for ReLU networks)
        self.params = {
            "W": (rng.standard_normal((out_ch, in_ch, k, k)) * np.sqrt(2.0 / fan_in)).astype(dtype),
            "b": np.zeros(out_ch, dtype=dtype),
        }
        self.grads = {n: np.zeros_like(p) for n, p in self.params.items()}
        self.k, self.stride, self.pad = k, stride, pad

    def forward(self, x):
        W, b = self.params["W"], self.params["b"]
        F = W.shape[0]
        cols, Ho, Wo = im2col(x, self.k, self.stride, self.pad)
        out = cols @ W.reshape(F, -1).T + b                      # (N*Ho*Wo, F)
        self.cache = (x.shape, cols, Ho, Wo)
        return out.reshape(x.shape[0], Ho, Wo, F).transpose(0, 3, 1, 2)

    def backward(self, dout):
        x_shape, cols, Ho, Wo = self.cache
        W = self.params["W"]
        F = W.shape[0]
        d = dout.transpose(0, 2, 3, 1).reshape(-1, F)            # (N*Ho*Wo, F)
        self.grads["W"] = (d.T @ cols).reshape(W.shape)          # dL/dW
        self.grads["b"] = d.sum(axis=0)                          # dL/db
        dcols = d @ W.reshape(F, -1)                             # dL/d(patches)
        return ACTIVE_COL2IM(dcols, x_shape, self.k, self.stride, self.pad, Ho, Wo)


class ReLU:
    params, grads = {}, {}

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask                                  # gradient passes only where x > 0


class MaxPool2D:
    """2 x 2 max pooling with stride 2 (H and W must be even)."""
    params, grads = {}, {}

    def forward(self, x):
        N, C, H, W = x.shape
        Ho, Wo = H // 2, W // 2
        # group every 2x2 window into the last axis (length 4)
        win = x.reshape(N, C, Ho, 2, Wo, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, Ho, Wo, 4)
        self.idx = win.argmax(axis=-1)                           # where the max came from
        self.x_shape = x.shape
        return np.take_along_axis(win, self.idx[..., None], axis=-1)[..., 0]

    def backward(self, dout):
        N, C, H, W = self.x_shape
        Ho, Wo = H // 2, W // 2
        dwin = np.zeros((N, C, Ho, Wo, 4), dtype=dout.dtype)
        # only the max element of each window receives the gradient
        np.put_along_axis(dwin, self.idx[..., None], dout[..., None], axis=-1)
        return dwin.reshape(N, C, Ho, Wo, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)


class Flatten:
    params, grads = {}, {}

    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, n_in, n_out, rng=None, dtype=np.float32, he=True):
        rng = rng or np.random.default_rng()
        scale = np.sqrt((2.0 if he else 1.0) / n_in)
        self.params = {
            "W": (rng.standard_normal((n_in, n_out)) * scale).astype(dtype),
            "b": np.zeros(n_out, dtype=dtype),
        }
        self.grads = {n: np.zeros_like(p) for n, p in self.params.items()}

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        self.grads["W"] = self.x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T


class SoftmaxCrossEntropy:
    """Softmax + cross-entropy loss together (their combined gradient is simply p - y)."""

    def forward(self, logits, y):
        z = logits - logits.max(axis=1, keepdims=True)           # numerical stability
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        self.p = np.exp(logp)
        self.y = y
        return -logp[np.arange(len(y)), y].mean()

    def backward(self):
        d = self.p.copy()
        d[np.arange(len(self.y)), self.y] -= 1.0
        return d / len(self.y)


# ============================================================================================
# 3. Model and Adam optimiser
# ============================================================================================
class Sequential:
    def __init__(self, layers):
        self.layers = layers
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, y):
        return self.loss_fn.forward(self.forward(x), y)

    def backward(self):
        d = self.loss_fn.backward()
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return d

    def param_list(self):
        """[(name, layer, key)] for every trainable array."""
        out = []
        for i, layer in enumerate(self.layers):
            for key in layer.params:
                out.append((f"{i}_{type(layer).__name__}.{key}", layer, key))
        return out

    def n_params(self):
        return sum(layer.params[k].size for _, layer, k in self.param_list())

    def predict_proba(self, x, batch=1000):
        outs = []
        for i in range(0, len(x), batch):
            z = self.forward(x[i:i + batch])
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            outs.append(e / e.sum(axis=1, keepdims=True))
        return np.concatenate(outs)

    def predict(self, x, batch=1000):
        return self.predict_proba(x, batch).argmax(axis=1)

    def save(self, path):
        np.savez(path, **{n: layer.params[k] for n, layer, k in self.param_list()})

    def load(self, path):
        data = np.load(path)
        for n, layer, k in self.param_list():
            layer.params[k] = data[n].astype(layer.params[k].dtype)


def build_cnn(c1=16, c2=32, hidden=128, n_classes=10, img=28, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    flat = c2 * (img // 4) * (img // 4)
    return Sequential([
        Conv2D(1, c1, 3, 1, 1, rng, dtype), ReLU(), MaxPool2D(),
        Conv2D(c1, c2, 3, 1, 1, rng, dtype), ReLU(), MaxPool2D(),
        Flatten(),
        Dense(flat, hidden, rng, dtype), ReLU(),
        Dense(hidden, n_classes, rng, dtype, he=False),
    ])


class Adam:
    """Adam optimiser (Kingma & Ba, 2015), lr=0.001, betas=(0.9, 0.999), eps=1e-7."""

    def __init__(self, model, lr=1e-3, b1=0.9, b2=0.999, eps=1e-7):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, b1, b2, eps
        self.t = 0
        self.m = {n: np.zeros_like(l.params[k]) for n, l, k in model.param_list()}
        self.v = {n: np.zeros_like(l.params[k]) for n, l, k in model.param_list()}

    def step(self):
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for n, layer, k in self.model.param_list():
            g = layer.grads[k]
            self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
            self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
            layer.params[k] -= (lr_t * self.m[n] / (np.sqrt(self.v[n]) + self.eps)).astype(g.dtype)
# NETWORK-END


# ============================================================================================
# 4. Training loops
# ============================================================================================
def evaluate(model, x, y, batch=1000):
    """Average loss and accuracy of the model on (x, y)."""
    loss, correct = 0.0, 0
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        loss += model.loss(xb, yb) * len(xb)
        correct += (model.loss_fn.p.argmax(1) == yb).sum()
    return float(loss / len(x)), float(correct / len(x))


def train_one_epoch(model, opt, x, y, batch, rng, on_batch=None, stop=None):
    """
    One pass over the training data in a random order.
      on_batch(done, total, running_loss, running_acc, batch_loss) is called after every mini-batch (optional)
      stop is a threading.Event; if it gets set, training stops after the current batch
    Returns (average loss, accuracy, finished_whole_epoch)
    """
    order = rng.permutation(len(x))
    tot_loss, correct, seen = 0.0, 0, 0
    for i in range(0, len(x), batch):
        idx = order[i:i + batch]
        xb, yb = x[idx], y[idx]
        loss = model.loss(xb, yb)          # forward
        model.backward()                   # backward (our own backprop)
        opt.step()                         # Adam update
        tot_loss += loss * len(idx)
        correct += (model.loss_fn.p.argmax(1) == yb).sum()
        seen += len(idx)
        if on_batch is not None:
            on_batch(seen, len(x), tot_loss / seen, correct / seen, float(loss))
        if stop is not None and stop.is_set():
            return float(tot_loss / seen), float(correct / seen), False
    return float(tot_loss / len(x)), float(correct / len(x)), True


# ============================================================================================
# 5. Gradient checking
# ============================================================================================
EPS = 1e-5
GC_RNG = np.random.default_rng(42)


def rel_error(a, n):
    return float(np.linalg.norm(a - n) / max(1e-12, np.linalg.norm(a) + np.linalg.norm(n)))


def numeric_grad(f, arr):
    """Central-difference gradient of scalar f() w.r.t. every element of arr (changed in place)."""
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = arr[i]
        arr[i] = old + EPS
        fp = f()
        arr[i] = old - EPS
        fm = f()
        arr[i] = old
        g[i] = (fp - fm) / (2 * EPS)
    return g


# ---------------------------------------------------------------------------
# 1) Each layer on its own:  loss = sum(layer(x) * R)  with a fixed random R
# ---------------------------------------------------------------------------
def check_layer(name, layer, x):
    out = layer.forward(x)
    R = GC_RNG.standard_normal(out.shape)
    f = lambda: float(np.sum(layer.forward(x) * R))
    layer.forward(x)
    dx = layer.backward(R)
    results = {f"{name}: input": rel_error(dx, numeric_grad(f, x))}
    for k, p in layer.params.items():
        layer.forward(x)
        layer.backward(R)
        analytic = layer.grads[k].copy()
        results[f"{name}: {k}"] = rel_error(analytic, numeric_grad(f, p))
    return results


def layer_checks():
    res = {}
    f64 = np.float64
    res.update(check_layer("Conv2D 3x3 pad1", Conv2D(2, 3, 3, 1, 1, GC_RNG, f64), GC_RNG.standard_normal((2, 2, 6, 6))))
    res.update(check_layer("Conv2D 3x3 stride2", Conv2D(2, 3, 3, 2, 0, GC_RNG, f64), GC_RNG.standard_normal((2, 2, 7, 7))))
    res.update(check_layer("ReLU", ReLU(), GC_RNG.standard_normal((2, 3, 4, 4))))
    res.update(check_layer("MaxPool 2x2", MaxPool2D(), GC_RNG.standard_normal((2, 3, 6, 6))))
    res.update(check_layer("Flatten", Flatten(), GC_RNG.standard_normal((2, 3, 2, 2))))
    res.update(check_layer("Dense", Dense(7, 5, GC_RNG, f64), GC_RNG.standard_normal((4, 7))))

    # softmax + cross-entropy
    sce = SoftmaxCrossEntropy()
    z = GC_RNG.standard_normal((5, 4))
    y = GC_RNG.integers(0, 4, 5)
    sce.forward(z, y)
    res["Softmax+CrossEntropy: input"] = rel_error(sce.backward(), numeric_grad(lambda: sce.forward(z, y), z))
    return res


# ---------------------------------------------------------------------------
# 2) The whole network end to end (same architecture, tiny sizes)
# ---------------------------------------------------------------------------
def network_check(model=None):
    model = model or build_cnn(c1=2, c2=3, hidden=6, n_classes=4, img=8, seed=1, dtype=np.float64)
    x = GC_RNG.standard_normal((3, 1, 8, 8))
    y = GC_RNG.integers(0, 4, 3)
    f = lambda: model.loss(x, y)
    res = {}
    for name, layer, k in model.param_list():
        model.loss(x, y)
        model.backward()
        analytic = layer.grads[k].copy()
        res[name] = rel_error(analytic, numeric_grad(f, layer.params[k]))
    model.loss(x, y)
    res["input image"] = rel_error(model.backward(), numeric_grad(f, x))
    return res, model.n_params()


# ---------------------------------------------------------------------------
# 3) Proof that the check catches bugs: break col2im on purpose
#    (overwrite overlapping patches with "=" instead of adding them with "+=")
# ---------------------------------------------------------------------------
def buggy_col2im(cols, x_shape, k, stride, pad, Ho, Wo):
    N, C, H, W = x_shape
    cols = cols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] = cols[:, :, i, j]  # BUG
    return dxp[:, :, pad:pad + H, pad:pad + W]


def print_table(title, res):
    print(f"\n{title}")
    print("-" * 62)
    for k, v in res.items():
        status = "PASS" if v < 1e-7 else ("CHECK" if v < 1e-3 else "FAIL")
        print(f"{k:<44}{v:>10.2e}  {status}")


def use_buggy_col2im(on):
    """Swap the planted bug in or out of Conv2D.backward."""
    global ACTIVE_COL2IM
    ACTIVE_COL2IM = buggy_col2im if on else col2im


def gradcheck_main():
    os.makedirs("results", exist_ok=True)
    layers_res = layer_checks()
    print_table("Gradient check - each layer on its own", layers_res)

    net_res, n = network_check()
    print_table(f"Gradient check - whole network ({n} parameters, every one checked)", net_res)

    use_buggy_col2im(True)
    try:
        bug_res, _ = network_check()
    finally:
        use_buggy_col2im(False)
    print_table("Same check with a deliberate bug in col2im (should FAIL)", bug_res)

    worst = max(list(layers_res.values()) + list(net_res.values()))
    print(f"\nWorst relative error (correct code): {worst:.2e}")
    with open("results/gradient_check.json", "w") as f:
        json.dump({"layers": layers_res, "network": net_res, "network_params": n,
                   "with_bug": bug_res, "worst": worst}, f, indent=2)


# ============================================================================================
# 6. Sanity checks
# ============================================================================================
def sanity_main():
    os.makedirs("results", exist_ok=True)
    (xtr, ytr), (xte, yte) = load_mnist()
    xtr, xte = to_float(xtr), to_float(xte)

    # 1. loss at initialisation
    model = build_cnn(seed=0)
    init_loss, init_acc = evaluate(model, xtr[:1000], ytr[:1000])
    print(f"1) loss at the start: {init_loss:.3f}   (expected about ln(10) = {math.log(10):.3f}); "
          f"accuracy {init_acc * 100:.1f}% (chance = 10%)")

    # 2. overfit 100 images
    model = build_cnn(seed=1)
    opt = Adam(model, lr=1e-3)
    xs, ys = xtr[:100], ytr[:100]
    curve_loss, curve_acc = [], []
    t0 = time.time()
    steps = 150
    for step in range(steps):
        loss = model.loss(xs, ys)
        curve_loss.append(float(loss))
        curve_acc.append(float((model.loss_fn.p.argmax(1) == ys).mean()))
        model.backward()
        opt.step()
    final_loss, final_acc = evaluate(model, xs, ys)
    test_loss, test_acc = evaluate(model, xte, yte)
    reached = next((i for i, a in enumerate(curve_acc) if a == 1.0), None)
    print(f"2) overfit 100 images: training accuracy {final_acc * 100:.0f}% (first reached at step {reached}), "
          f"loss {final_loss:.4f} after {steps} steps ({time.time() - t0:.1f}s)")
    print(f"   the same tiny model on the 10,000 test images: {test_acc * 100:.1f}%  "
          f"(memorising is not learning: it needs the full 55,000 images to generalise)")

    out = {"init_loss": init_loss, "init_acc": init_acc, "expected_init_loss": math.log(10),
           "overfit": {"n_images": 100, "steps": steps, "final_train_acc": final_acc, "final_loss": final_loss,
                       "first_step_at_100pct": reached, "test_acc_of_tiny_model": test_acc,
                       "loss_curve": curve_loss, "acc_curve": curve_acc}}
    with open("results/sanity_checks.json", "w") as f:
        json.dump(out, f, indent=2)


# ============================================================================================
# 7. Command-line training
# ============================================================================================
def train_main(epochs=10, batch=64, lr=1e-3, seed=0):
    args = argparse.Namespace(epochs=epochs, batch=batch, lr=lr, seed=seed)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    (xtr, ytr), (xte, yte) = load_mnist()
    (xtr, ytr), (xva, yva) = split_validation(xtr, ytr)
    xtr, xva, xte = to_float(xtr), to_float(xva), to_float(xte)
    print(f"train {len(xtr)}  val {len(xva)}  test {len(xte)}")

    model = build_cnn(seed=args.seed)
    model.save("models/numpy_cnn_init.npz")
    opt = Adam(model, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    print(f"parameters: {model.n_params():,}")

    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"]}
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta, _ = train_one_epoch(model, opt, xtr, ytr, args.batch, rng)
        dt = time.time() - t0
        vl, va = evaluate(model, xva, yva)
        for k, v in zip(hist, [tl, ta, vl, va, dt]):
            hist[k].append(float(v))
        print(f"epoch {ep:2d}  loss {tl:.4f}  acc {ta:.4f}  val_loss {vl:.4f}  val_acc {va:.4f}  ({dt:.1f}s)",
              flush=True)

    model.save("models/numpy_cnn.npz")
    t0 = time.time()
    test_loss, test_acc = evaluate(model, xte, yte)
    infer_time = time.time() - t0
    np.save("results/test_preds.npy", model.predict(xte))
    hist.update(test_loss=test_loss, test_acc=test_acc, test_infer_time=float(infer_time),
                params=int(model.n_params()), args=vars(args))
    with open("results/history.json", "w") as f:
        json.dump(hist, f, indent=2)
    print(f"TEST accuracy {test_acc:.4f}  loss {test_loss:.4f}  (10,000 images in {infer_time:.2f}s)")


# ============================================================================================
# 8. Analysis and charts
# ============================================================================================
matplotlib.use("Agg")


OUT = "results"
ORANGE = "#f47230"
CHART_INK, CHART_INK2, GRID = "#191919", "#666666", "#e6e6e6"

CHART_RC = ({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": CHART_INK,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": CHART_INK2, "axes.linewidth": 0.8,
    "xtick.color": CHART_INK2, "ytick.color": CHART_INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def code_lines():
    """Real code lines (no blanks, comments or docstrings) of the network part of this file."""
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    part = src[src.index("# NETWORK-START"):src.index("# NETWORK-END")]
    n, in_doc = 0, False
    for line in part.splitlines():
        s = line.strip()
        if s.startswith('"""'):
            if not (len(s) > 3 and s.endswith('"""')):
                in_doc = not in_doc
            continue
        if in_doc or not s or s.startswith("#"):
            continue
        n += 1
    return n


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(a) + np.linalg.norm(b)))


def analyze_main():
    import matplotlib.pyplot as plt
    plt.rcParams.update(CHART_RC)
    os.makedirs(OUT, exist_ok=True)
    hn = json.load(open(f"{OUT}/history.json"))
    gc = json.load(open(f"{OUT}/gradient_check.json"))
    (xtr_u8, ytr), (xte_u8, yte) = load_mnist()
    xte = to_float(xte_u8)

    np_model = build_cnn()
    np_model.load("models/numpy_cnn.npz")

    # ---------------- test-set analysis ----------------
    pn = np.load(f"{OUT}/test_preds.npy")
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (yte, pn), 1)
    per_class = {int(c): float(cm[c, c] / cm[c].sum()) for c in range(10)}
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((int(off[i, j]), i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:5]
    summary = {
        "test_acc": hn["test_acc"], "test_loss": hn["test_loss"], "params": hn["params"],
        "errors": int((pn != yte).sum()),
        "sec_per_epoch": float(np.mean(hn["epoch_time"])), "total_train_sec": float(np.sum(hn["epoch_time"])),
        "infer_10k_sec": hn["test_infer_time"], "best_val_acc": max(hn["val_acc"]),
        "code_lines": code_lines(),
        "gradient_check_worst": gc["worst"],
        "per_class_acc": per_class,
        "top_confusions": [{"true": i, "pred": j, "count": c} for c, i, j in pairs],
        "epochs": hn["args"]["epochs"],
    }
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class_acc"}, indent=2))

    # ---------------- charts ----------------
    ep = np.arange(1, len(hn["val_acc"]) + 1)

    # learning curves: two panels (never a dual axis)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, np.array(hn["val_acc"]) * 100, color=BLUE, lw=2, marker="o", ms=5)
    ax[1].plot(ep, hn["train_loss"], color=BLUE, lw=2, marker="o", ms=5, label="training")
    ax[1].plot(ep, hn["val_loss"], color=NAVY, lw=2, marker="s", ms=5, label="validation")
    ax[0].set_title("Validation accuracy (%)")
    ax[1].set_title("Loss")
    ax[1].legend(loc="upper right")
    for a in ax:
        a.set_xlabel("Epoch")
        a.set_xticks(ep)
    fig.savefig(f"{OUT}/learning_curves.png")
    plt.close(fig)

    # confusion matrix - errors only (diagonal shown as gray text)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(off, cmap=SEQ, vmin=0, vmax=max(1, off.max()))
    for i in range(10):
        for j in range(10):
            if i == j:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5, color="#9c9c9c")
            elif off[i, j]:
                ax.text(j, i, off[i, j], ha="center", va="center", fontsize=9,
                        color="white" if off[i, j] > off.max() * 0.55 else CHART_INK)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.grid(False)
    ax.set_title("Test-set mistakes of our NumPy CNN (gray = correct)")
    fig.savefig(f"{OUT}/confusion_matrix.png")
    plt.close(fig)

    # a few training images (one row per digit)
    fig, axs = plt.subplots(4, 10, figsize=(8, 3.3))
    for d in range(10):
        ids = np.where(ytr == d)[0][:4]
        for r in range(4):
            axs[r, d].imshow(xtr_u8[ids[r]], cmap="gray_r")
            axs[r, d].axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(f"{OUT}/mnist_samples.png")
    plt.close(fig)

    # misclassified examples
    wrong = np.where(pn != yte)[0]
    probs = np_model.predict_proba(xte[wrong])
    order = np.argsort(-probs.max(1))[:18]
    fig, axs = plt.subplots(3, 6, figsize=(9, 5))
    for a, k in zip(axs.flat, order):
        i = wrong[k]
        a.imshow(xte_u8[i], cmap="gray_r")
        a.set_title(f"true {yte[i]} → {pn[i]}\n({min(probs[k].max() * 100, 99.9):.1f}% sure)", fontsize=9,
                    loc="center", fontweight="normal")
        a.axis("off")
    fig.suptitle("Mistakes the network was most confident about", x=0.02, ha="left", fontweight="bold")
    fig.savefig(f"{OUT}/misclassified.png")
    plt.close(fig)

    # learned first-layer filters
    W1 = np_model.layers[0].params["W"][:, 0]
    fig, axs = plt.subplots(2, 8, figsize=(8, 2.4))
    lim = np.abs(W1).max()
    for a, w in zip(axs.flat, W1):
        a.imshow(w, cmap=DIV, vmin=-lim, vmax=lim)
        a.axis("off")
    fig.suptitle("16 learned 3×3 filters of the first conv layer (blue = negative, red = positive)",
                 x=0.02, ha="left", fontweight="bold", fontsize=11)
    fig.savefig(f"{OUT}/filters.png")
    plt.close(fig)

    # feature maps for one test digit
    idx = int(np.where(yte == 7)[0][0])
    x1 = xte[idx:idx + 1]
    a1 = np_model.layers[1].forward(np_model.layers[0].forward(x1))[0]
    fig, axs = plt.subplots(2, 9, figsize=(10, 2.6))
    axs[0, 0].imshow(xte_u8[idx], cmap="gray_r")
    axs[0, 0].set_title("input", fontsize=9, loc="center", fontweight="normal")
    axs[1, 0].axis("off")
    for a, m in zip([*axs[0, 1:], *axs[1, 1:]], a1):
        a.imshow(m, cmap="magma")
    for a in axs.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.suptitle("What the first conv layer sees: 16 feature maps after ReLU", x=0.02, ha="left",
                 fontweight="bold", fontsize=11)
    fig.savefig(f"{OUT}/feature_maps.png")
    plt.close(fig)

    # gradient check: correct code vs deliberate bug
    keys = list(gc["network"].keys())
    pretty = {"0_Conv2D.W": "conv1 W", "0_Conv2D.b": "conv1 b", "3_Conv2D.W": "conv2 W", "3_Conv2D.b": "conv2 b",
              "7_Dense.W": "dense1 W", "7_Dense.b": "dense1 b", "9_Dense.W": "dense2 W", "9_Dense.b": "dense2 b",
              "input image": "input image"}
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axvspan(1e-13, 1e-7, color="#eaf3e6", zorder=0)
    ax.axvspan(1e-3, 10, color="#fbe9e9", zorder=0)
    ax.scatter([gc["network"][k] for k in keys], y, s=60, color=BLUE, label="correct code", zorder=3,
               edgecolors="white", linewidths=1.5)
    ax.scatter([gc["with_bug"][k] for k in keys], y, s=60, color=ORANGE, marker="D",
               label="bug planted in col2im", zorder=3, edgecolors="white", linewidths=1.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-12, 5)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty.get(k, k) for k in keys])
    ax.set_ylim(len(keys) - 0.5, -1.3)
    ax.text(2e-12, -0.95, "correct zone (< 1e-7)", color="#3c7a2a", fontsize=9, va="center")
    ax.text(1.3e-3, -0.95, "bug zone (> 1e-3)", color="#b83a3a", fontsize=9, va="center")
    ax.set_xlabel("Relative error: backprop vs numerical gradient (log scale)")
    ax.set_title("Gradient check of the whole network")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{OUT}/gradient_check.png")
    plt.close(fig)
    print("charts saved to results/")


# ============================================================================================
# 9. Drawing preprocessing
# ============================================================================================
def prepare(img):
    """img: PIL 'L' image, white ink on black (any size).  Returns float32 (1, 1, 28, 28) in [0, 1], or None if empty."""
    a = np.asarray(img, dtype=np.float32)
    ys, xs = np.nonzero(a > 20)
    if len(xs) == 0:
        return None
    crop = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    s = 20.0 / max(w, h)
    crop = crop.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    out = np.zeros((28, 28), np.float32)
    c = np.asarray(crop, np.float32) / 255.0
    ch, cw = c.shape
    top, left = (28 - ch) // 2, (28 - cw) // 2
    out[top:top + ch, left:left + cw] = c
    tot = out.sum()
    cy = (out.sum(1) * np.arange(28)).sum() / tot
    cx = (out.sum(0) * np.arange(28)).sum() / tot
    out = np.roll(out, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return out[None, None]


# ============================================================================================
# 10. GUI
# ============================================================================================
MODEL_PATH = os.path.join("models", "numpy_cnn.npz")
TEAM = "Mahmoud Abbas 241017381  ·  Moataz Ayman 241015922"


def to_photo(arr, size, cmap=None):
    """2-D float array (0..1) -> Tk image of size x size pixels (nearest-neighbour, so pixels stay visible)."""
    a = np.clip(arr, 0, 1)
    if cmap is None:
        img = Image.fromarray((a * 255).astype(np.uint8), "L")
    else:
        img = Image.fromarray((cmap(a)[..., :3] * 255).astype(np.uint8), "RGB")
    return ImageTk.PhotoImage(img.resize((size, size), Image.NEAREST))


class ProbBars(tk.Canvas):
    """Ten horizontal bars showing the softmax probability of each digit."""

    def __init__(self, parent, px, width=300):
        self.px = px
        self.w = px(width)
        self.rowh = px(25)
        super().__init__(parent, width=self.w, height=self.rowh * 10 + px(4), bg=PANEL, highlightthickness=0)
        self.show(None)

    def show(self, p, true_label=None):
        px = self.px
        self.delete("all")
        best = -1 if p is None else int(np.argmax(p))
        x0, x1 = px(26), self.w - px(48)
        for k in range(10):
            y = px(2) + k * self.rowh
            self.create_text(px(10), y + self.rowh / 2, text=str(k), font=("TkDefaultFont", 11, "bold"),
                             fill=GREEN if k == true_label else INK)
            self.create_rectangle(x0, y + px(5), x1, y + self.rowh - px(5), fill=TRACK, outline="")
            if p is not None:
                w = (x1 - x0) * float(p[k])
                self.create_rectangle(x0, y + px(5), x0 + max(w, 1), y + self.rowh - px(5),
                                      fill=BLUE if k == best else LIGHT, outline="")
                self.create_text(x1 + px(6), y + self.rowh / 2, text=f"{p[k] * 100:.0f}%", anchor="w",
                                 fill=MUTED, font=("TkDefaultFont", 9))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CNN from Scratch - MNIST digit recognizer")
        self.configure(bg=BG)
        self.S = max(1.0, self.winfo_fpixels("1i") / 96.0)
        self.px = lambda n: int(round(n * self.S))
        self.setup_style()

        self.q = queue.Queue()
        self.busy = None                       # name of the running background job, or None
        self.stop_event = threading.Event()
        self.model = build_cnn()
        self.model_label = tk.StringVar()
        self.load_default_model(quiet=True)

        (xtr, ytr), (xte, yte) = load_mnist()
        self.xtr_u8, self.ytr = xtr, ytr
        self.xte_u8, self.yte = xte, yte
        self.xte = to_float(xte)
        self.test_preds = None

        self.build_header()
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=self.px(12), pady=(self.px(6), self.px(12)))
        self.nb = nb
        for name, builder in [("  Draw  ", self.build_draw), ("  Test images  ", self.build_test),
                              ("  Train  ", self.build_train), ("  Checks  ", self.build_checks),
                              ("  Network  ", self.build_network)]:
            frame = ttk.Frame(nb, style="Panel.TFrame", padding=self.px(14))
            nb.add(frame, text=name)
            builder(frame)

        w, h = self.px(1180), self.px(800)
        w, h = min(w, self.winfo_screenwidth() - 40), min(h, self.winfo_screenheight() - 80)
        self.geometry(f"{w}x{h}")
        self.minsize(self.px(980), self.px(640))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self.poll)
        self.show_test_image(0)

    # ------------------------------------------------------------------ setup
    def setup_style(self):
        fams = set(tkfont.families())
        fam = next((f for f in ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in fams), "TkDefaultFont")
        for name in ["TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"]:
            tkfont.nametofont(name).configure(family=fam, size=10)
        self.fam = fam
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=PANEL, foreground=INK, font=(fam, 10))
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", padding=(self.px(12), self.px(7)), font=(fam, 11), background="#dde3f0")
        st.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", BLUE)])
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=PANEL)
        st.configure("Muted.TLabel", foreground=MUTED, background=PANEL)
        st.configure("H.TLabel", font=(fam, 13, "bold"), background=PANEL)
        st.configure("TLabelframe", background=PANEL)
        st.configure("TLabelframe.Label", background=PANEL, font=(fam, 11, "bold"))
        st.configure("TCheckbutton", background=PANEL)
        st.configure("TButton", padding=(self.px(10), self.px(5)))
        st.configure("Accent.TButton", background=BLUE, foreground="white")
        st.map("Accent.TButton", background=[("disabled", "#a9c4ea"), ("active", "#1b64be")])
        st.configure("Treeview", rowheight=self.px(24), font=(fam, 10))
        st.configure("Treeview.Heading", font=(fam, 10, "bold"))
        st.configure("Horizontal.TProgressbar", background=BLUE, troughcolor=TRACK)

    def build_header(self):
        bar = tk.Frame(self, bg=INK)
        bar.pack(fill="x")
        tk.Label(bar, text="CNN from Scratch", bg=INK, fg="white", font=(self.fam, 17, "bold")).pack(
            side="left", padx=(self.px(16), self.px(10)), pady=self.px(10))
        tk.Label(bar, text="handwritten digits · NumPy only", bg=INK, fg=LIGHT, font=(self.fam, 11)).pack(
            side="left", pady=self.px(10))
        right = tk.Frame(bar, bg=INK)
        right.pack(side="right", padx=self.px(16))
        tk.Label(right, text=TEAM, bg=INK, fg="white", font=(self.fam, 10)).pack(anchor="e")
        tk.Label(right, textvariable=self.model_label, bg=INK, fg=LIGHT, font=(self.fam, 10)).pack(anchor="e")

    def load_default_model(self, quiet=False):
        if not os.path.exists(MODEL_PATH):
            self.model_label.set("No trained model yet: use the Train tab")
            return
        m = build_cnn()
        m.load(MODEL_PATH)
        self.model = m
        acc = ""
        try:
            acc = f" · test accuracy {json.load(open('results/history.json'))['test_acc'] * 100:.2f}%"
        except Exception:
            pass
        self.model_label.set(f"Model: {MODEL_PATH}{acc}")
        self.test_preds = None
        if not quiet:
            self.refresh_after_model_change()

    def refresh_after_model_change(self):
        self.predict_drawing()
        self.show_test_image(self.test_idx)
        self.draw_filters()

    # ------------------------------------------------------------------ background jobs
    def run_job(self, name, target):
        if self.busy:
            messagebox.showinfo("Busy", f"Please wait: '{self.busy}' is still running.")
            return False
        self.busy = name
        self.stop_event.clear()
        threading.Thread(target=self._job_wrapper, args=(target,), daemon=True).start()
        return True

    def _job_wrapper(self, target):
        try:
            target()
        except Exception as e:  # show the error instead of failing silently
            msg = str(e)
            self.ui(lambda: messagebox.showerror("Error", msg))
        finally:
            self.ui(self._job_done)

    def _job_done(self):
        self.busy = None
        self.set_train_buttons(False)

    def ui(self, fn):
        """Run fn in the GUI thread (worker threads must not touch widgets directly)."""
        self.q.put(fn)

    def poll(self):
        try:
            while True:
                self.q.get_nowait()()
        except queue.Empty:
            pass
        self.after(50, self.poll)

    def on_close(self):
        self.stop_event.set()
        self.destroy()

    # ================================================================== DRAW TAB
    def build_draw(self, f):
        px = self.px
        self.pad = px(336)
        left = ttk.Frame(f, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="n", padx=(0, px(24)))
        ttk.Label(left, text="Draw a digit (0-9)", style="H.TLabel").pack(anchor="w")
        self.canvas = tk.Canvas(left, width=self.pad, height=self.pad, bg="black", cursor="pencil",
                                highlightthickness=1, highlightbackground="#999")
        self.canvas.pack(pady=(px(6), px(8)))
        row = ttk.Frame(left, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Button(row, text="Clear  (C)", command=self.clear_drawing).pack(side="left")
        ttk.Button(row, text="Undo stroke", command=self.undo_stroke).pack(side="left", padx=px(8))
        ttk.Label(left, text="Left mouse: draw    Right mouse: erase\nDraw big and centred, like on paper.",
                  style="Muted.TLabel").pack(anchor="w", pady=(px(8), 0))

        mid = ttk.Frame(f, style="Panel.TFrame")
        mid.grid(row=0, column=1, sticky="n", padx=(0, px(24)))
        ttk.Label(mid, text="Prediction", style="H.TLabel").pack(anchor="w")
        top = ttk.Frame(mid, style="Panel.TFrame")
        top.pack(anchor="w", pady=(px(4), px(6)))
        self.big = tk.Label(top, text="?", font=(self.fam, 64, "bold"), fg=BLUE, bg=PANEL, width=2)
        self.big.pack(side="left")
        self.conf = tk.Label(top, text="draw something", font=(self.fam, 12), fg=MUTED, bg=PANEL, justify="left")
        self.conf.pack(side="left", padx=px(8))
        self.draw_bars = ProbBars(mid, px)
        self.draw_bars.pack(anchor="w")

        right = ttk.Frame(f, style="Panel.TFrame")
        right.grid(row=0, column=2, sticky="n")
        ttk.Label(right, text="What the network sees", style="H.TLabel").pack(anchor="w")
        ttk.Label(right, text="cropped, scaled to 20 px, centred in 28 × 28", style="Muted.TLabel").pack(anchor="w")
        self.seen = tk.Label(right, bg="black", width=px(112), height=px(112))
        self.seen.pack(anchor="w", pady=(px(4), px(14)))
        ttk.Label(right, text="First conv layer: 16 feature maps", style="H.TLabel").pack(anchor="w")
        ttk.Label(right, text="each filter lights up a different part of the stroke", style="Muted.TLabel").pack(
            anchor="w")
        grid = ttk.Frame(right, style="Panel.TFrame")
        grid.pack(anchor="w", pady=px(4))
        self.fmap_labels = []
        for i in range(16):
            lab = tk.Label(grid, bg="black", width=px(52), height=px(52))
            lab.grid(row=i // 4, column=i % 4, padx=px(2), pady=px(2))
            self.fmap_labels.append(lab)

        self.strokes, self.cur = [], None
        self.pending = None
        self.img = Image.new("L", (280, 280), 0)
        self.canvas.bind("<ButtonPress-1>", lambda e: self.stroke_start(e, 255))
        self.canvas.bind("<ButtonPress-3>", lambda e: self.stroke_start(e, 0))
        self.canvas.bind("<B1-Motion>", self.stroke_move)
        self.canvas.bind("<B3-Motion>", self.stroke_move)
        self.canvas.bind("<ButtonRelease-1>", self.stroke_end)
        self.canvas.bind("<ButtonRelease-3>", self.stroke_end)
        self.bind("<KeyPress-c>", lambda e: self.nb.index("current") == 0 and self.clear_drawing())
        self.bind("<Escape>", lambda e: self.nb.index("current") == 0 and self.clear_drawing())
        self.blank_feature_maps()

    def _to_img(self, e):
        k = 280.0 / self.pad
        return (min(max(e.x, 0), self.pad) * k, min(max(e.y, 0), self.pad) * k)

    def stroke_start(self, e, value):
        self.cur = (value, [self._to_img(e)])
        self.strokes.append(self.cur)
        self.render_strokes(last_only=True)
        self.schedule_predict()

    def stroke_move(self, e):
        if self.cur is None:
            return
        self.cur[1].append(self._to_img(e))
        self.render_strokes(last_only=True)
        self.schedule_predict()

    def stroke_end(self, _):
        self.cur = None
        self.predict_drawing()

    def render_strokes(self, last_only=False):
        """Draw strokes on the screen canvas and into the 280x280 image the network uses."""
        k = self.pad / 280.0
        if not last_only:
            self.canvas.delete("all")
            self.img = Image.new("L", (280, 280), 0)
        d = ImageDraw.Draw(self.img)
        for value, pts in (self.strokes[-1:] if last_only else self.strokes):
            r = 11 if value else 22
            color = "white" if value else "black"
            seg = pts[-2:] if last_only else pts
            for (x0, y0), (x1, y1) in zip(seg, seg[1:]):
                d.line([(x0, y0), (x1, y1)], fill=value, width=2 * r)
                self.canvas.create_line(x0 * k, y0 * k, x1 * k, y1 * k, fill=color, width=2 * r * k, capstyle="round")
            for (x, y) in (seg[-1:] if last_only else seg):
                d.ellipse([x - r, y - r, x + r, y + r], fill=value)
                self.canvas.create_oval((x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k, fill=color, outline=color)

    def schedule_predict(self):
        if self.pending is None:
            self.pending = self.after(40, self.predict_drawing)

    def clear_drawing(self):
        self.strokes = []
        self.render_strokes()
        self.predict_drawing()

    def undo_stroke(self):
        if self.strokes:
            self.strokes.pop()
        self.render_strokes()
        self.predict_drawing()

    def blank_feature_maps(self):
        blank = to_photo(np.zeros((28, 28)), self.px(52))
        self._fm_imgs = [blank]
        for lab in self.fmap_labels:
            lab.configure(image=blank)
        self._seen_img = to_photo(np.zeros((28, 28)), self.px(112))
        self.seen.configure(image=self._seen_img)

    def predict_drawing(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        x = prepare(self.img)
        if x is None:
            self.big.config(text="?")
            self.conf.config(text="draw something")
            self.draw_bars.show(None)
            self.blank_feature_maps()
            return
        p = self.model.predict_proba(x)[0]
        d = int(p.argmax())
        self.big.config(text=str(d))
        self.conf.config(text=f"{p[d] * 100:.1f}%\nconfident")
        self.draw_bars.show(p)
        self._seen_img = to_photo(x[0, 0], self.px(112))
        self.seen.configure(image=self._seen_img)
        maps = self.model.layers[1].forward(self.model.layers[0].forward(x))[0]
        self._fm_imgs = []
        for lab, m in zip(self.fmap_labels, maps):
            img = to_photo(m / max(m.max(), 1e-6), self.px(52), matplotlib.colormaps["magma"])
            self._fm_imgs.append(img)
            lab.configure(image=img)

    # ================================================================== TEST TAB
    def build_test(self, f):
        px = self.px
        self.test_idx = 0
        left = ttk.Frame(f, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="n", padx=(0, px(28)))
        ttk.Label(left, text="Browse the 10,000 test images", style="H.TLabel").pack(anchor="w")
        ttk.Label(left, text="The network never saw these during training.", style="Muted.TLabel").pack(anchor="w")
        row = ttk.Frame(left, style="Panel.TFrame")
        row.pack(anchor="w", pady=(px(8), px(4)))
        self.test_img = tk.Label(row, bg="white", width=px(196), height=px(196))
        self.test_img.pack(side="left")
        info = ttk.Frame(row, style="Panel.TFrame")
        info.pack(side="left", padx=px(16), anchor="n")
        self.test_title = ttk.Label(info, text="", style="Muted.TLabel")
        self.test_title.pack(anchor="w")
        self.test_true = ttk.Label(info, text="", font=(self.fam, 14))
        self.test_true.pack(anchor="w", pady=(px(6), 0))
        self.test_pred = tk.Label(info, text="", font=(self.fam, 14, "bold"), bg=PANEL)
        self.test_pred.pack(anchor="w")
        self.test_verdict = tk.Label(info, text="", font=(self.fam, 12, "bold"), bg=PANEL)
        self.test_verdict.pack(anchor="w", pady=(px(6), 0))
        nav = ttk.Frame(left, style="Panel.TFrame")
        nav.pack(anchor="w", pady=px(6))
        ttk.Button(nav, text="◀ Previous", command=lambda: self.show_test_image(self.test_idx - 1)).pack(side="left")
        ttk.Button(nav, text="Random", command=lambda: self.show_test_image(np.random.randint(10000))).pack(
            side="left", padx=px(6))
        ttk.Button(nav, text="Next ▶", command=lambda: self.show_test_image(self.test_idx + 1)).pack(side="left")
        ttk.Button(nav, text="Next mistake", style="Accent.TButton", command=self.next_mistake).pack(
            side="left", padx=px(6))
        go = ttk.Frame(left, style="Panel.TFrame")
        go.pack(anchor="w", pady=(0, px(8)))
        ttk.Label(go, text="Image number (0-9999):").pack(side="left")
        self.idx_var = tk.StringVar(value="0")
        ent = ttk.Entry(go, textvariable=self.idx_var, width=7)
        ent.pack(side="left", padx=px(6))
        ent.bind("<Return>", lambda e: self.go_to_index())
        ttk.Button(go, text="Go", command=self.go_to_index).pack(side="left")
        self.test_bars = ProbBars(left, px)
        self.test_bars.pack(anchor="w")

        right = ttk.Frame(f, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)
        ttk.Label(right, text="Whole test set", style="H.TLabel").pack(anchor="w")
        row2 = ttk.Frame(right, style="Panel.TFrame")
        row2.pack(anchor="w", fill="x", pady=px(6))
        self.eval_btn = ttk.Button(row2, text="Evaluate all 10,000 images", style="Accent.TButton",
                                   command=self.evaluate_test_set)
        self.eval_btn.pack(side="left")
        self.eval_prog = ttk.Progressbar(row2, length=px(200), maximum=10000)
        self.eval_prog.pack(side="left", padx=px(10))
        self.eval_result = ttk.Label(right, text="Shows the accuracy and which digits get confused with which.",
                                     style="Muted.TLabel")
        self.eval_result.pack(anchor="w")
        self.cm_fig = Figure(figsize=(5.0, 4.4), dpi=100 * self.S)
        self.cm_ax = self.cm_fig.add_subplot(111)
        self.cm_ax.axis("off")
        self.cm_canvas = FigureCanvasTkAgg(self.cm_fig, master=right)
        self.cm_canvas.get_tk_widget().pack(anchor="w", fill="both", expand=True)
        self.cm_canvas.mpl_connect("button_press_event", self.on_cm_click)
        self.cm_hint = ttk.Label(right, text="", style="Muted.TLabel")
        self.cm_hint.pack(anchor="w")
        self.cm_filter = None

    def show_test_image(self, i):
        i = int(i) % 10000
        self.test_idx = i
        self.idx_var.set(str(i))
        p = self.model.predict_proba(self.xte[i:i + 1])[0]
        pred, true = int(p.argmax()), int(self.yte[i])
        self._test_photo = ImageTk.PhotoImage(
            Image.fromarray(255 - self.xte_u8[i]).resize((self.px(196), self.px(196)), Image.NEAREST))
        self.test_img.configure(image=self._test_photo)
        self.test_title.config(text=f"Test image #{i}")
        self.test_true.config(text=f"True label:   {true}")
        self.test_pred.config(text=f"Prediction:   {pred}   ({p[pred] * 100:.1f}%)", fg=INK)
        ok = pred == true
        self.test_verdict.config(text="✔ correct" if ok else "✘ mistake", fg=GREEN if ok else RED)
        self.test_bars.show(p, true_label=true)

    def go_to_index(self):
        try:
            self.show_test_image(int(self.idx_var.get()))
        except ValueError:
            pass

    def next_mistake(self):
        if self.test_preds is None:
            self.eval_result.config(text="Finding mistakes: evaluating the test set first...")
            self.evaluate_test_set(then=self.next_mistake)
            return
        wrong = np.where(self.test_preds != self.yte)[0]
        if self.cm_filter is not None:
            t, pr = self.cm_filter
            wrong = wrong[(self.yte[wrong] == t) & (self.test_preds[wrong] == pr)]
        if len(wrong) == 0:
            return
        after = wrong[wrong > self.test_idx]
        self.show_test_image(after[0] if len(after) else wrong[0])

    def evaluate_test_set(self, then=None):
        model = self.model

        def job():
            t0 = time.time()
            preds = []
            for i in range(0, 10000, 500):
                preds.append(model.predict(self.xte[i:i + 500]))
                self.ui(lambda n=i + 500: self.eval_prog.configure(value=n))
            preds = np.concatenate(preds)
            dt = time.time() - t0
            self.ui(lambda: self.show_evaluation(preds, dt, then))

        self.eval_prog.configure(value=0)
        self.run_job("Evaluating the test set", job)

    def show_evaluation(self, preds, dt, then=None):
        self.test_preds = preds
        acc = (preds == self.yte).mean()
        self.eval_result.config(text=f"Accuracy {acc * 100:.2f}%\n{(preds != self.yte).sum()} mistakes out of "
                                     f"10,000 images  ·  {dt:.1f} s", style="H.TLabel")
        cm = np.zeros((10, 10), int)
        np.add.at(cm, (self.yte, preds), 1)
        off = cm.copy()
        np.fill_diagonal(off, 0)
        ax = self.cm_ax
        ax.clear()
        ax.axis("on")
        ax.imshow(off, cmap=SEQ, vmin=0, vmax=max(1, off.max()))
        for i in range(10):
            for j in range(10):
                if i == j:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="#9c9c9c")
                elif off[i, j]:
                    ax.text(j, i, off[i, j], ha="center", va="center", fontsize=8.5,
                            color="white" if off[i, j] > off.max() * 0.55 else INK)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("Predicted digit")
        ax.set_ylabel("True digit")
        ax.set_title("Mistakes (gray = correct)", fontsize=10, loc="left")
        self.cm_fig.tight_layout()
        self.cm_canvas.draw()
        self.cm_hint.config(text="Click a blue cell to step through those mistakes with 'Next mistake'.")
        if then:
            then()

    def on_cm_click(self, ev):
        if self.test_preds is None or ev.xdata is None or ev.ydata is None:
            return
        t, pr = int(round(ev.ydata)), int(round(ev.xdata))
        if t == pr or not (0 <= t <= 9 and 0 <= pr <= 9):
            self.cm_filter = None
            self.cm_hint.config(text="Showing all mistakes. Click a blue cell to filter.")
            return
        self.cm_filter = (t, pr)
        n = int(((self.yte == t) & (self.test_preds == pr)).sum())
        self.cm_hint.config(text=f"Filter: true {t} predicted as {pr} ({n} images). Click the diagonal to clear.")
        self.test_idx = -1
        self.next_mistake()

    # ================================================================== TRAIN TAB
    def build_train(self, f):
        px = self.px
        left = ttk.Frame(f, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="n", padx=(0, px(20)))
        ttk.Label(left, text="Train a new network from scratch", style="H.TLabel").pack(anchor="w")
        ttk.Label(left, text="Random starting weights, our own backprop and Adam.", style="Muted.TLabel").pack(
            anchor="w", pady=(0, px(8)))
        box = ttk.LabelFrame(left, text="Settings", padding=px(10))
        box.pack(anchor="w", fill="x")
        self.ep_var = tk.StringVar(value="2")
        self.n_var = tk.StringVar(value="10,000")
        self.bs_var = tk.StringVar(value="64")
        self.lr_var = tk.StringVar(value="0.001")
        self.seed_var = tk.StringVar(value="0")
        rows = [("Epochs", ttk.Spinbox(box, from_=1, to=30, textvariable=self.ep_var, width=8)),
                ("Training images", ttk.Combobox(box, textvariable=self.n_var, width=8, state="readonly",
                                                 values=["2,000", "10,000", "30,000", "55,000"])),
                ("Batch size", ttk.Combobox(box, textvariable=self.bs_var, width=8, state="readonly",
                                            values=["32", "64", "128"])),
                ("Learning rate", ttk.Combobox(box, textvariable=self.lr_var, width=8, state="readonly",
                                               values=["0.0003", "0.001", "0.003", "0.01"])),
                ("Random seed", ttk.Spinbox(box, from_=0, to=999, textvariable=self.seed_var, width=8))]
        for r, (lab, w) in enumerate(rows):
            ttk.Label(box, text=lab).grid(row=r, column=0, sticky="w", pady=px(3))
            w.grid(row=r, column=1, sticky="w", padx=(px(10), 0))
        ttk.Label(left, text="55,000 images = the full training set\n(about 30 s per epoch on a laptop).",
                  style="Muted.TLabel").pack(anchor="w", pady=(px(6), px(8)))
        btns = ttk.Frame(left, style="Panel.TFrame")
        btns.pack(anchor="w")
        self.start_btn = ttk.Button(btns, text="Start training", style="Accent.TButton", command=self.start_training)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop_event.set, state="disabled")
        self.stop_btn.pack(side="left", padx=px(8))
        self.train_prog = ttk.Progressbar(left, length=px(260), maximum=1000)
        self.train_prog.pack(anchor="w", pady=(px(12), px(4)))
        self.train_status = ttk.Label(left, text="Not started.", style="Muted.TLabel", justify="left")
        self.train_status.pack(anchor="w")
        box2 = ttk.LabelFrame(left, text="Model", padding=px(10))
        box2.pack(anchor="w", fill="x", pady=(px(14), 0))
        self.save_btn = ttk.Button(box2, text="Save as default model", command=self.save_trained, state="disabled")
        self.save_btn.pack(anchor="w")
        ttk.Button(box2, text="Reload default model", command=lambda: self.load_default_model()).pack(
            anchor="w", pady=(px(6), 0))
        ttk.Label(box2, text="After training, the Draw and Test tabs\nuse the new network straight away.",
                  style="Muted.TLabel").pack(anchor="w", pady=(px(6), 0))

        right = ttk.Frame(f, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)
        self.tr_fig = Figure(figsize=(6.4, 3.6), dpi=100 * self.S)
        self.tr_ax1 = self.tr_fig.add_subplot(121)
        self.tr_ax2 = self.tr_fig.add_subplot(122)
        self.tr_canvas = FigureCanvasTkAgg(self.tr_fig, master=right)
        self.tr_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.reset_train_plot()
        ttk.Label(right, text="Log", style="H.TLabel").pack(anchor="w", pady=(px(6), 0))
        self.log = tk.Text(right, height=8, font=("Courier", 10), bg="#f7f8fb", relief="flat",
                           highlightthickness=1, highlightbackground="#d5dbef")
        self.log.pack(fill="x")
        self.trained_model = None

    def reset_train_plot(self):
        for ax, title in [(self.tr_ax1, "Training loss (smoothed)"), (self.tr_ax2, "Validation accuracy (%)")]:
            ax.clear()
            ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
            ax.grid(color="#e6e6e6")
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
        self.tr_ax1.set_xlabel("Epochs", fontsize=9)
        self.tr_ax2.set_xlabel("Epoch", fontsize=9)
        self.tr_fig.tight_layout()
        self.tr_canvas.draw_idle()

    def write_log(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_train_buttons(self, running):
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        if not running and self.trained_model is not None:
            self.save_btn.configure(state="normal")

    def start_training(self):
        try:
            epochs = int(self.ep_var.get())
            n = int(self.n_var.get().replace(",", ""))
            bs = int(self.bs_var.get())
            lr = float(self.lr_var.get())
            seed = int(self.seed_var.get())
        except ValueError:
            messagebox.showerror("Settings", "Please check the training settings.")
            return
        self.reset_train_plot()
        self.log.delete("1.0", "end")
        self.loss_pts, self.val_pts = [], []

        def job():
            (xtr, ytr), (xva, yva) = split_validation(self.xtr_u8, self.ytr)
            xtr, ytr = to_float(xtr[:n]), ytr[:n]
            xva = to_float(xva)
            model = build_cnn(seed=seed)
            opt = Adam(model, lr=lr)
            rng = np.random.default_rng(seed)
            self.ui(lambda: self.write_log(f"Training on {n:,} images, {epochs} epochs, batch {bs}, lr {lr}, "
                                           f"{model.n_params():,} parameters"))
            t_start = time.time()
            last = [0.0]
            ema = [None]                      # smoothed batch loss for the chart
            for ep in range(1, epochs + 1):
                def on_batch(done, total, loss, acc, batch_loss, ep=ep):
                    ema[0] = batch_loss if ema[0] is None else 0.95 * ema[0] + 0.05 * batch_loss
                    now = time.time()
                    if now - last[0] < 0.25 and done < total:
                        return
                    last[0] = now
                    frac = ((ep - 1) + done / total) / epochs
                    left = (now - t_start) / max(frac, 1e-9) * (1 - frac)
                    sm = ema[0]
                    self.ui(lambda: self.update_train_progress(ep, epochs, done, total, loss, acc, frac, left, sm))

                tl, ta, finished = train_one_epoch(model, opt, xtr, ytr, bs, rng, on_batch, self.stop_event)
                vl, va = evaluate(model, xva, yva)
                self.ui(lambda ep=ep, tl=tl, ta=ta, vl=vl, va=va: self.epoch_done(ep, tl, ta, vl, va))
                if not finished:
                    self.ui(lambda: self.write_log("Stopped by user."))
                    break
            te_loss, te_acc = evaluate(model, self.xte, self.yte)
            total_t = time.time() - t_start
            self.ui(lambda: self.training_finished(model, te_acc, total_t))

        if self.run_job("Training", job):
            self.set_train_buttons(True)
            self.save_btn.configure(state="disabled")

    def update_train_progress(self, ep, epochs, done, total, loss, acc, frac, left, smooth):
        self.train_prog.configure(value=frac * 1000)
        self.train_status.config(text=f"Epoch {ep}/{epochs} · {done:,}/{total:,} images\n"
                                      f"running loss {loss:.3f} · accuracy {acc * 100:.1f}%\n"
                                      f"about {left:.0f} s left")
        self.loss_pts.append((ep - 1 + done / total, smooth))
        a = self.tr_ax1
        for line in list(a.lines):
            line.remove()
        xs, ys = zip(*self.loss_pts)
        a.plot(xs, ys, color=BLUE, lw=2)
        a.relim()
        a.autoscale_view()
        self.tr_canvas.draw_idle()

    def epoch_done(self, ep, tl, ta, vl, va):
        self.write_log(f"epoch {ep:2d}  train loss {tl:.4f}  train acc {ta * 100:.2f}%  "
                       f"val loss {vl:.4f}  val acc {va * 100:.2f}%")
        self.val_pts.append((ep, va * 100))
        a = self.tr_ax2
        for art in list(a.lines) + list(a.texts):
            art.remove()
        xs, ys = zip(*self.val_pts)
        a.plot(xs, ys, color=NAVY, lw=2, marker="o", ms=6)
        for x, y in self.val_pts[-1:]:
            a.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        a.set_xticks(xs)
        a.relim()
        a.autoscale_view()
        a.margins(x=0.2, y=0.3)
        self.tr_canvas.draw_idle()

    def training_finished(self, model, te_acc, total_t):
        self.trained_model = model
        self.model = model
        self.test_preds = None
        self.train_prog.configure(value=1000)
        self.train_status.config(text=f"Finished in {total_t:.0f} s.\nTest accuracy {te_acc * 100:.2f}%")
        self.write_log(f"Test accuracy on 10,000 images: {te_acc * 100:.2f}%  ({total_t:.0f} s in total)")
        self.model_label.set(f"Model: trained in this app (not saved) · test accuracy {te_acc * 100:.2f}%")
        self.refresh_after_model_change()

    def save_trained(self):
        if self.trained_model is None:
            return
        if not messagebox.askyesno("Save model", f"Replace {MODEL_PATH} with the network you just trained?"):
            return
        self.trained_model.save(MODEL_PATH)
        self.model_label.set(f"Model: {MODEL_PATH} (just trained and saved)")
        self.write_log(f"Saved to {MODEL_PATH}")

    # ================================================================== CHECKS TAB
    def build_checks(self, f):
        px = self.px
        left = ttk.Frame(f, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, px(24)))
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=2)
        f.rowconfigure(0, weight=1)
        ttk.Label(left, text="Gradient checking", style="H.TLabel").pack(anchor="w")
        ttk.Label(left, style="Muted.TLabel", justify="left", text=(
            "Compares our backprop with the numerical gradient  [L(w+ε) − L(w−ε)] / 2ε\n"
            "for every weight. Relative error below 1e-7 means the backward pass is correct.")).pack(
            anchor="w", pady=(0, px(8)))
        row = ttk.Frame(left, style="Panel.TFrame")
        row.pack(anchor="w", fill="x")
        self.gc_btn = ttk.Button(row, text="Run gradient check", style="Accent.TButton", command=self.run_gradcheck)
        self.gc_btn.pack(side="left")
        self.bug_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Plant a bug in col2im ( = instead of += )", variable=self.bug_var).pack(
            side="left", padx=px(14))
        self.gc_summary = tk.Label(left, text="", font=(self.fam, 12, "bold"), bg=PANEL)
        self.gc_summary.pack(anchor="w", pady=(px(8), px(4)))
        cols = ("check", "error", "result")
        self.gc_tree = ttk.Treeview(left, columns=cols, show="headings", height=17)
        for c, w, t in [("check", 300, "What is checked"), ("error", 120, "Relative error"), ("result", 90, "Result")]:
            self.gc_tree.heading(c, text=t, anchor="w")
            self.gc_tree.column(c, width=px(w), anchor="w")
        self.gc_tree.tag_configure("pass", foreground=GREEN)
        self.gc_tree.tag_configure("fail", foreground=RED)
        self.gc_tree.tag_configure("group", font=(self.fam, 10, "bold"))
        sb = ttk.Scrollbar(left, orient="vertical", command=self.gc_tree.yview)
        self.gc_tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.gc_tree.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(f, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        ttk.Label(right, text="Sanity checks", style="H.TLabel").pack(anchor="w")
        b1 = ttk.LabelFrame(right, text="1. Loss at the start", padding=px(10))
        b1.pack(fill="x", pady=(px(6), px(10)))
        ttk.Label(b1, style="Muted.TLabel", justify="left", wraplength=px(400), text=(
            "With random weights the network should guess evenly over 10 classes, "
            "so the first loss should be close to ln(10) = 2.303.")).pack(anchor="w")
        ttk.Button(b1, text="Check", command=self.run_init_loss).pack(anchor="w", pady=(px(6), 0))
        self.init_result = ttk.Label(b1, text="", font=(self.fam, 11, "bold"), justify="left")
        self.init_result.pack(anchor="w", pady=(px(4), 0))
        b2 = ttk.LabelFrame(right, text="2. Overfit 100 images", padding=px(10))
        b2.pack(fill="both", expand=True)
        ttk.Label(b2, style="Muted.TLabel", justify="left", wraplength=px(400), text=(
            "A correct network must be able to memorise 100 images perfectly. "
            "If it cannot, backprop or the optimiser is broken.")).pack(anchor="w")
        ttk.Button(b2, text="Run (about 15 s)", command=self.run_overfit).pack(anchor="w", pady=(px(6), 0))
        self.of_result = ttk.Label(b2, text="", font=(self.fam, 11, "bold"), justify="left")
        self.of_result.pack(anchor="w", pady=(px(4), 0))
        self.of_fig = Figure(figsize=(4.2, 2.3), dpi=100 * self.S)
        self.of_ax = self.of_fig.add_subplot(111)
        self.of_ax.axis("off")
        self.of_canvas = FigureCanvasTkAgg(self.of_fig, master=b2)
        self.of_canvas.get_tk_widget().pack(fill="both", expand=True)

    def run_gradcheck(self):
        bug = self.bug_var.get()
        self.gc_tree.delete(*self.gc_tree.get_children())
        self.gc_summary.config(text="Running...", fg=MUTED)

        def job():
            t0 = time.time()
            use_buggy_col2im(bug)
            try:
                layers = layer_checks()
                net, n = network_check()
            finally:
                use_buggy_col2im(False)
            dt = time.time() - t0
            self.ui(lambda: self.show_gradcheck(layers, net, n, bug, dt))

        self.run_job("Gradient check", job)

    def show_gradcheck(self, layers, net, n, bug, dt):
        pretty = {"0_Conv2D.W": "conv1 weights", "0_Conv2D.b": "conv1 bias", "3_Conv2D.W": "conv2 weights",
                  "3_Conv2D.b": "conv2 bias", "7_Dense.W": "dense1 weights", "7_Dense.b": "dense1 bias",
                  "9_Dense.W": "dense2 weights", "9_Dense.b": "dense2 bias", "input image": "input image"}
        t = self.gc_tree
        t.insert("", "end", values=("Each layer on its own", "", ""), tags=("group",))
        for k, v in layers.items():
            ok = v < 1e-7
            t.insert("", "end", values=("   " + k, f"{v:.2e}", "PASS" if ok else "FAIL"), tags=("pass" if ok else "fail",))
        t.insert("", "end", values=(f"Whole network ({n} weights)", "", ""), tags=("group",))
        for k, v in net.items():
            ok = v < 1e-7
            t.insert("", "end", values=("   " + pretty.get(k, k), f"{v:.2e}", "PASS" if ok else "FAIL"),
                     tags=("pass" if ok else "fail",))
        allv = list(layers.values()) + list(net.values())
        fails = sum(v >= 1e-7 for v in allv)
        if fails == 0:
            self.gc_summary.config(text=f"All {len(allv)} checks passed · worst error {max(allv):.1e} · {dt:.1f} s",
                                   fg=GREEN)
        else:
            self.gc_summary.config(text=f"{fails} of {len(allv)} checks FAILED"
                                        + (" (the planted bug was caught)" if bug else ""), fg=RED)

    def run_init_loss(self):
        def job():
            m = build_cnn(seed=int(time.time()) % 1000)
            loss, acc = evaluate(m, to_float(self.xtr_u8[:1000]), self.ytr[:1000])
            self.ui(lambda: self.init_result.config(
                text=f"Loss {loss:.3f}  (expected about {math.log(10):.3f})\n"
                     f"Accuracy {acc * 100:.1f}%  (chance is 10%)", foreground=GREEN if abs(loss - math.log(10)) < 0.5 else RED))

        self.run_job("Loss check", job)

    def run_overfit(self):
        self.of_result.config(text="Training on 100 images...", foreground=MUTED)

        def job():
            m = build_cnn(seed=1)
            opt = Adam(m, lr=1e-3)
            xs, ys = to_float(self.xtr_u8[:100]), self.ytr[:100]
            losses, accs = [], []
            for step in range(150):
                losses.append(float(m.loss(xs, ys)))
                accs.append(float((m.loss_fn.p.argmax(1) == ys).mean()))
                m.backward()
                opt.step()
                if step % 10 == 0:
                    self.ui(lambda l=list(losses): self.plot_overfit(l))
                if self.stop_event.is_set():
                    return
            fl, fa = evaluate(m, xs, ys)
            reached = next((i for i, a in enumerate(accs) if a == 1.0), None)
            self.ui(lambda: self.plot_overfit(losses))
            self.ui(lambda: self.of_result.config(
                text=f"Training accuracy {fa * 100:.0f}%, loss {fl:.4f}\n100% first reached at step {reached}",
                foreground=GREEN if fa == 1.0 else RED))

        self.run_job("Overfit check", job)

    def plot_overfit(self, losses):
        a = self.of_ax
        a.clear()
        a.axis("on")
        a.plot(range(len(losses)), losses, color=BLUE, lw=2)
        a.set_yscale("log")
        a.set_title("Loss on the 100 images (log scale)", fontsize=9, loc="left")
        a.set_xlabel("step", fontsize=8)
        a.tick_params(labelsize=8)
        a.grid(color="#e6e6e6")
        self.of_fig.tight_layout()
        self.of_canvas.draw_idle()

    # ================================================================== NETWORK TAB
    def build_network(self, f):
        px = self.px
        left = ttk.Frame(f, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="n", padx=(0, px(24)))
        ttk.Label(left, text="Architecture", style="H.TLabel").pack(anchor="w")
        tree = ttk.Treeview(left, columns=("layer", "shape", "params"), show="headings", height=10)
        for c, w, t in [("layer", 220, "Layer"), ("shape", 110, "Output shape"), ("params", 105, "Parameters")]:
            tree.heading(c, text=t, anchor="w")
            tree.column(c, width=px(w), anchor="w")
        rows = [("Input", "1×28×28", "-"), ("Conv 3×3, 16 filters, pad 1", "16×28×28", "160"),
                ("ReLU", "16×28×28", "0"), ("Max pool 2×2", "16×14×14", "0"),
                ("Conv 3×3, 32 filters, pad 1", "32×14×14", "4,640"), ("ReLU", "32×14×14", "0"),
                ("Max pool 2×2", "32×7×7", "0"), ("Flatten", "1,568", "0"), ("Dense 128 + ReLU", "128", "200,832"),
                ("Dense 10 + softmax", "10", "1,290")]
        for r in rows:
            tree.insert("", "end", values=r)
        tree.pack(anchor="w")
        ttk.Label(left, text=f"Total: {self.model.n_params():,} trainable parameters", font=(self.fam, 11, "bold")).pack(
            anchor="w", pady=(px(6), px(10)))
        ttk.Label(left, style="Muted.TLabel", justify="left", text=(
            "Every layer is written by hand in this one Python file:\n"
            "forward pass + backward pass, NumPy only.\n"
            "Convolution uses im2col (patches -> one matrix multiply);\n"
            "its backward pass adds overlapping patches back with col2im.")).pack(anchor="w")
        hist = None
        try:
            hist = json.load(open("results/history.json"))
        except Exception:
            pass
        if hist:
            ttk.Label(left, text=f"\nDefault model: trained for {len(hist['val_acc'])} epochs on 55,000 images,\n"
                                 f"test accuracy {hist['test_acc'] * 100:.2f}%", font=(self.fam, 11)).pack(anchor="w")

        right = ttk.Frame(f, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)
        self.net_fig = Figure(figsize=(6.2, 5.6), dpi=100 * self.S)
        self.net_canvas = FigureCanvasTkAgg(self.net_fig, master=right)
        self.net_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.net_hist = hist
        self.draw_filters()

    def draw_filters(self):
        fig = self.net_fig
        fig.clear()
        gs = fig.add_gridspec(3, 8, height_ratios=[1, 1, 2.4], hspace=0.25, top=0.9, bottom=0.08)
        W1 = self.model.layers[0].params["W"][:, 0]
        lim = np.abs(W1).max()
        for i in range(16):
            a = fig.add_subplot(gs[i // 8, i % 8])
            a.imshow(W1[i], cmap=DIV, vmin=-lim, vmax=lim)
            a.set_xticks([])
            a.set_yticks([])
        fig.text(0.02, 0.97, "Learned 3×3 filters of the first layer (blue negative, red positive)",
                 fontsize=10, fontweight="bold", va="top")
        if self.net_hist:
            a = fig.add_subplot(gs[2, :])
            ep = range(1, len(self.net_hist["val_acc"]) + 1)
            a.plot(ep, self.net_hist["train_loss"], color=BLUE, lw=2, marker="o", ms=4, label="training loss")
            a.plot(ep, self.net_hist["val_loss"], color=NAVY, lw=2, marker="s", ms=4, label="validation loss")
            a.set_xlabel("Epoch")
            a.set_xticks(list(ep))
            a.set_title("Default model: loss per epoch", fontsize=10, loc="left", fontweight="bold")
            a.legend(frameon=False)
            a.grid(color="#e6e6e6")
            for s in ["top", "right"]:
                a.spines[s].set_visible(False)
        self.net_canvas.draw_idle()


# ============================================================================================
# 11. Entry point
# ============================================================================================


def run_gui():
    if not HAVE_TK:
        print("The GUI needs tkinter. Windows/macOS: reinstall Python with tcl/tk. "
              "Linux: sudo apt install python3-tk")
        return
    try:  # sharp text on Windows high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()


def main():
    os.chdir(BASE)  # models/, data/ and results/ live next to this file
    ap = argparse.ArgumentParser(description="CNN from scratch on MNIST (NumPy only)")
    ap.add_argument("command", nargs="?", default="gui", choices=["gui", "gradcheck", "sanity", "train", "analyze"])
    ap.add_argument("--epochs", type=int, default=10, help="train: number of epochs")
    ap.add_argument("--batch", type=int, default=64, help="train: batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="train: learning rate")
    ap.add_argument("--seed", type=int, default=0, help="train: random seed")
    args = ap.parse_args()
    if args.command == "gui":
        matplotlib.use("TkAgg")
        run_gui()
    else:
        matplotlib.use("Agg")
        if args.command == "gradcheck":
            gradcheck_main()
        elif args.command == "sanity":
            sanity_main()
        elif args.command == "train":
            train_main(args.epochs, args.batch, args.lr, args.seed)
        elif args.command == "analyze":
            analyze_main()


if __name__ == "__main__":
    main()
