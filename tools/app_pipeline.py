"""
Еталонний конвеєр підготовки фото в Dino-Predictor (те, що BE має повторити на C#).

  1. Фото -> EXIF-орієнтація -> RGB -> довша сторона не більша за WORK_SIDE (bicubic), щоб маска і компоненти
     не працювали з масивами на десятки мегапікселів; модель однаково бачить 224 px.
  2. Маска фону u2net (як rembg.remove з моделлю u2net, яким робився датасет). Якщо краї фото чорні, кістка вже
     вирізана (як у датасеті): u2net темну кістку на чорному часто не бачить, тому маска - за яскравістю.
  3. Компоненти маски, відсів лінійок і шкал, кістки - як у remove_bg_split_new.py.
  4. Найбільша кістка вирізається на чорному фоні з м'яким краєм і відступом.
  5. Тензор для класифікатора: коротка сторона -> 224 (bicubic), центральний кроп 224, /255.
     Нормалізація mean/std - всередині ONNX-моделі.
"""
import os
import importlib.util

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

U2NET = os.path.expanduser("~/.u2net/u2net.onnx")
U2NET_SIZE = 320
U2NET_MEAN, U2NET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
INPUT_SIZE = 224
WORK_SIDE = 1024
BACKGROUND_LEVEL = 12
CUT_OUT_BORDER_SHARE = 0.97

_spec = importlib.util.spec_from_file_location(
    "remove_bg_split_new", os.path.join(os.path.dirname(os.path.abspath(__file__)), "remove_bg_split_new.py"))
split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split)


def is_cut_out(rgb):
    h, w, _ = rgb.shape
    b = max(2, round(min(h, w) * 0.01))
    frame = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                            rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    return (frame.max(axis=1) <= BACKGROUND_LEVEL).mean() >= CUT_OUT_BORDER_SHARE


class Pipeline:
    def __init__(self, u2net=U2NET):
        self.session = ort.InferenceSession(u2net, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def mask(self, img):
        x = np.asarray(img.resize((U2NET_SIZE, U2NET_SIZE), Image.LANCZOS), np.float32)
        x = (x / max(x.max(), 1e-6) - U2NET_MEAN) / U2NET_STD
        pred = self.session.run(None, {self.input: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        pred = (pred - pred.min()) / (pred.max() - pred.min())
        small = Image.fromarray((pred.clip(0, 1) * 255).astype(np.uint8), "L")
        return np.asarray(small.resize(img.size, Image.LANCZOS))

    def largest_bone(self, path):
        """Повертає (кістка RGB на чорному фоні або None, кількість знайдених кісток)."""
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        scale = WORK_SIDE / max(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
        rgb = np.asarray(img)
        if is_cut_out(rgb):
            alpha = np.where(rgb.max(axis=2) > BACKGROUND_LEVEL, 255, 0).astype(np.uint8)
        else:
            alpha = self.mask(img)
        color = rgb * (alpha > 0)[..., None]
        rgba = np.dstack([color, alpha]).astype(np.uint8)
        found, _ = split.bones(rgba, color.astype(np.float32))
        if not found:
            return None, 0
        biggest = max(found, key=lambda c: c.sum())
        return split.cut(rgba, color, biggest).convert("RGB"), len(found)


def to_tensor(img):
    w, h = img.size
    nw, nh = (INPUT_SIZE, int(INPUT_SIZE * h / w)) if w <= h else (int(INPUT_SIZE * w / h), INPUT_SIZE)
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - INPUT_SIZE) / 2)), int(round((nh - INPUT_SIZE) / 2))
    x = np.asarray(img.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE)), np.float32) / 255
    return x.transpose(2, 0, 1)[None]
