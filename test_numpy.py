"""YOLOv8n modelini ultralytics ve PyTorch OLMADAN dener. Yalnizca numpy gerekir.

Kullanim:
  1. Bu dosyayi "restored" klasorunun yanina koy.
  2. Ayni yere bir fotograf koy (jpg, png veya bmp).
  3. python test_numpy.py            klasordeki ilk fotografi kullanir
     python test_numpy.py foto.jpg   belirli bir fotografi kullanir

Fotografi acmak icin OpenCV (cv2) veya Pillow (PIL) kullanilir. Ikisi de yoksa
fotografi Paint ile "24 bit Bit Eslem (.bmp)" olarak kaydet, o da calisir.
"""
import importlib.util
import io
import pickle
import struct
import sys
import time
import zipfile
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "restored" / "yolov8n.pt"
SIZE, CONF, IOU = 640, 0.25, 0.5


def has(package):
    return importlib.util.find_spec(package) is not None


if not has("numpy"):
    found = [p for p in ("torch", "onnxruntime", "cv2", "PIL") if has(p)]
    sys.exit("HATA: numpy yok. Python " + sys.version.split()[0]
             + ", bulunan paketler: " + (", ".join(found) or "hicbiri")
             + "\nCalistir: python -m pip install numpy")

import numpy as np  # noqa: E402


# --- .pt dosyasini PyTorch olmadan okuma -------------------------------------

DTYPES = {"HalfStorage": np.float16, "FloatStorage": np.float32,
          "DoubleStorage": np.float64, "LongStorage": np.int64}


def rebuild_tensor(storage, offset, size, stride, *_):
    steps = [s * storage.itemsize for s in stride]
    return np.lib.stride_tricks.as_strided(storage[offset:], size, steps).copy()


class ModelReader(pickle.Unpickler):
    """Dosyadaki hicbir kodu calistirmaz: siniflarin yerine bos kaliplar koyar."""

    def __init__(self, archive):
        name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        super().__init__(io.BytesIO(archive.read(name)))
        self.archive, self.root = archive, name[:-len("data.pkl")]

    def find_class(self, module, name):
        known = {"OrderedDict": OrderedDict, "Size": tuple, "set": set,
                 "_rebuild_tensor_v2": rebuild_tensor,
                 "_rebuild_parameter": lambda data, *_: data, **DTYPES}
        if module.split(".")[0] in ("torch", "ultralytics", "collections",
                                    "builtins", "__builtin__"):
            if name in known:
                return known[name]
            if module.split(".")[0] in ("torch", "ultralytics"):
                return type(name, (), {})
        raise pickle.UnpicklingError(f"beklenmeyen icerik: {module}.{name}")

    def persistent_load(self, pid):
        return np.frombuffer(self.archive.read(f"{self.root}data/{pid[2]}"), pid[1])


# --- Ag katmanlari -----------------------------------------------------------

def conv2d(x, weight, bias, stride, pad):
    out, _, k, _ = weight.shape
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    win = win[:, ::stride, ::stride]
    h, w = win.shape[1:3]
    columns = win.transpose(0, 3, 4, 1, 2).reshape(-1, h * w)
    return (weight.reshape(out, -1) @ columns + bias[:, None]).reshape(out, h, w)


def conv_params(conv, bn=None):
    p = conv._parameters
    weight = p["weight"].astype(np.float32)
    if bn is None:
        return weight, p["bias"].astype(np.float32)
    scale = bn._parameters["weight"].astype(np.float32) / np.sqrt(
        bn._buffers["running_var"].astype(np.float32) + bn.eps)
    shift = bn._parameters["bias"] - bn._buffers["running_mean"] * scale
    return weight * scale[:, None, None, None], shift.astype(np.float32)


def max_pool5(x):
    view = np.lib.stride_tricks.sliding_window_view
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-np.inf)
    return view(view(x, 5, axis=1).max(-1), 5, axis=2).max(-1)


def run(module, x):
    kind, sub = type(module).__name__, module._modules
    if kind == "Conv":
        conv = sub["conv"]
        y = conv2d(x, *conv_params(conv, sub["bn"]), conv.stride[0], conv.padding[0])
        with np.errstate(over="ignore"):
            return y / (1 + np.exp(-y))
    if kind == "Conv2d":
        return conv2d(x, *conv_params(module), module.stride[0], module.padding[0])
    if kind == "Sequential":
        for layer in sub.values():
            x = run(layer, x)
        return x
    if kind == "Bottleneck":
        y = run(sub["cv2"], run(sub["cv1"], x))
        return x + y if module.add else y
    if kind == "C2f":
        y = run(sub["cv1"], x)
        parts = [y[:len(y) // 2], y[len(y) // 2:]]
        for block in sub["m"]._modules.values():
            parts.append(run(block, parts[-1]))
        return run(sub["cv2"], np.concatenate(parts))
    if kind == "SPPF":
        parts = [run(sub["cv1"], x)]
        for _ in range(3):
            parts.append(max_pool5(parts[-1]))
        return run(sub["cv2"], np.concatenate(parts))
    if kind == "Upsample":
        return x.repeat(2, axis=1).repeat(2, axis=2)
    raise ValueError(f"desteklenmeyen katman: {kind}")


def detect(head, features, height):
    """Ham ciktiyi (x1, y1, x2, y2), guven ve sinif dizilerine cevirir."""
    boxes, scores = [], []
    for i, x in enumerate(features):
        dist = run(head._modules["cv2"]._modules[str(i)], x)
        cls = run(head._modules["cv3"]._modules[str(i)], x)
        _, h, w = x.shape
        dist = dist.reshape(4, 16, -1)
        dist = np.exp(dist - dist.max(1, keepdims=True))
        dist = (dist / dist.sum(1, keepdims=True) * np.arange(16)[:, None]).sum(1)
        cy, cx = np.mgrid[:h, :w].reshape(2, -1) + 0.5
        box = np.stack([cx - dist[0], cy - dist[1], cx + dist[2], cy + dist[3]], 1)
        boxes.append(box * (height / h))
        scores.append(1 / (1 + np.exp(-cls.reshape(len(cls), -1).T)))
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    return boxes, scores.max(1), scores.argmax(1)


def forward(model, x):
    outputs, height = [], x.shape[1]
    for layer in model._modules["model"]._modules.values():
        source = layer.f if isinstance(layer.f, (list, tuple)) else [layer.f]
        inputs = [x if j == -1 else outputs[j] for j in source]
        kind = type(layer).__name__
        if kind == "Detect":
            return detect(layer, inputs, height)
        x = np.concatenate(inputs) if kind == "Concat" else run(layer, inputs[0])
        outputs.append(x)
    raise ValueError("modelde Detect katmani yok")


def suppress(boxes, conf, cls):
    """Ayni nesnenin ust uste binen kutularindan en guvenlisini birakir."""
    order, keep = np.argsort(-conf), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        low = np.maximum(boxes[i, :2], boxes[rest, :2])
        high = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(high - low, 0, None).prod(1)
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[(iou <= IOU) | (cls[rest] != cls[i])]
    return keep


# --- Gorsel okuma, hazirlama ve yazma (RGB, uint8) ---------------------------

def read_image(path):
    if has("cv2"):
        import cv2
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            sys.exit(f"HATA: gorsel acilamadi: {path}")
        return image[:, :, ::-1].copy()
    if has("PIL"):
        from PIL import Image, ImageOps
        return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    raw = path.read_bytes()
    if raw[:2] != b"BM":
        sys.exit("HATA: cv2 ve PIL yok, bu yuzden yalnizca .bmp acilabilir.\n"
                 "Fotografi Paint'te '24 bit Bit Eslem (.bmp)' olarak kaydet.")
    start, (w, h), bits = (struct.unpack_from("<I", raw, 10)[0],
                           struct.unpack_from("<ii", raw, 18),
                           struct.unpack_from("<H", raw, 28)[0])
    if bits not in (24, 32):
        sys.exit("HATA: .bmp dosyasi 24 bit olmali.")
    step = (w * bits // 8 + 3) // 4 * 4
    rows = np.frombuffer(raw, np.uint8, step * abs(h), start).reshape(abs(h), step)
    image = rows[:, :w * bits // 8].reshape(abs(h), w, -1)[:, :, 2::-1]
    return (image[::-1] if h > 0 else image).copy()


def resize(image, new_h, new_w):
    def axis(old, new):
        pos = np.clip((np.arange(new) + 0.5) * old / new - 0.5, 0, old - 1)
        low = pos.astype(int)
        return low, np.minimum(low + 1, old - 1), (pos - low).astype(np.float32)
    y0, y1, fy = axis(image.shape[0], new_h)
    x0, x1, fx = axis(image.shape[1], new_w)
    fy, fx = fy[:, None, None], fx[None, :, None]
    top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return top * (1 - fy) + bottom * fy


def prepare(image):
    h, w = image.shape[:2]
    ratio = min(SIZE / h, SIZE / w)
    new_h, new_w = round(h * ratio), round(w * ratio)
    pad_h, pad_w = -new_h % 32, -new_w % 32
    top, left = round(pad_h / 2 - 0.1), round(pad_w / 2 - 0.1)
    canvas = np.full((new_h + pad_h, new_w + pad_w, 3), 114, np.float32)
    canvas[top:top + new_h, left:left + new_w] = resize(image, new_h, new_w).round()
    return canvas.transpose(2, 0, 1) / 255, ratio, top, left


def draw_and_save(image, found, stem):
    t = max(2, round(sum(image.shape[:2]) / 600))
    for _, _, (x1, y1, x2, y2) in found:
        for part in (image[y1:y1 + t, x1:x2], image[max(y2 - t, 0):y2, x1:x2],
                     image[y1:y2, x1:x1 + t], image[y1:y2, max(x2 - t, 0):x2]):
            part[:] = (255, 40, 40)
    labels = [(f"{name} {conf:.2f}", x1 + t + 2, y1 + t + 2)
              for name, conf, (x1, y1, _, _) in found]
    out = Path.cwd() / f"sonuc_{stem}.jpg"
    if has("cv2"):
        import cv2
        image = image[:, :, ::-1].copy()
        for text, x, y in labels:
            for color, width in (((0, 0, 0), 3 * t), ((255, 255, 255), t)):
                cv2.putText(image, text, (x, y + 11 * t), cv2.FONT_HERSHEY_SIMPLEX,
                            t / 2.5, color, max(1, width // 2), cv2.LINE_AA)
        cv2.imencode(".jpg", image)[1].tofile(str(out))
    elif has("PIL"):
        from PIL import Image, ImageDraw
        picture = Image.fromarray(image)
        pen = ImageDraw.Draw(picture)
        for text, x, y in labels:
            pen.rectangle(pen.textbbox((x, y), text), fill=(0, 0, 0))
            pen.text((x, y), text, fill=(255, 255, 255))
        picture.save(out, quality=92)
    else:
        out = out.with_suffix(".bmp")
        h, w = image.shape[:2]
        rows = np.zeros((h, (w * 3 + 3) // 4 * 4), np.uint8)
        rows[:, :w * 3] = image[::-1, :, ::-1].reshape(h, -1)
        out.write_bytes(struct.pack("<2sIIIIiiHHIIiiII", b"BM", 54 + rows.size, 0, 54,
                                    40, w, h, 1, 24, 0, rows.size, 0, 0, 0, 0)
                        + rows.tobytes())
    return out


def pick_image():
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        if not path.is_file():
            sys.exit(f"HATA: gorsel bulunamadi: {path}")
        return path
    images = sorted(p for p in HERE.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
                    and not p.name.startswith("sonuc_"))
    if not images:
        sys.exit(f"HATA: fotograf yok. Su klasore bir fotograf koy: {HERE}")
    return images[0]


def main():
    if len(sys.argv) > 2 or sys.argv[1:] in (["-h"], ["--help"]):
        sys.exit(__doc__)
    print("Python", sys.version.split()[0], "| numpy", np.__version__, "|",
          ", ".join(f"{p} {'VAR' if has(p) else 'yok'}"
                    for p in ("cv2", "PIL", "onnxruntime", "torch", "ultralytics")))
    if not MODEL.is_file():
        sys.exit(f"HATA: model yok: {MODEL}\nOnce calistir: python decode.py parts restored")
    path = pick_image()
    image = read_image(path)

    with zipfile.ZipFile(MODEL) as archive:
        model = ModelReader(archive).load()["model"]
    x, ratio, top, left = prepare(image)
    start = time.perf_counter()
    boxes, conf, cls = forward(model, x)
    seconds = time.perf_counter() - start

    good = conf > CONF
    boxes, conf, cls = boxes[good], conf[good], cls[good]
    keep = suppress(boxes, conf, cls)
    h, w = image.shape[:2]
    boxes = (boxes - [left, top, left, top]) / ratio
    boxes = np.clip(boxes, 0, [w, h, w, h]).round().astype(int)
    found = [(model.names[int(cls[i])], float(conf[i]), boxes[i].tolist()) for i in keep]

    print(f"Gorsel: {path.name} ({w}x{h})")
    print(f"Sure: {seconds:.1f} saniye")
    print(f"Bulunan nesne: {len(found)}")
    for name, score, box in found:
        print(f"  {name:<15} %{score * 100:.0f}  {box}")
    print(f"Kutulu gorsel: {draw_and_save(image, found, path.stem)}")
    print("TAMAM: model calisiyor")


if __name__ == "__main__":
    main()
