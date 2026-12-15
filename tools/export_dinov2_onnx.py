"""
Експорт фінальної моделі для Dino-Predictor: DINOv2 ViT-B/14 (v2b_u8, сід 0) -> ONNX з OOD-оцінкою в графі.

Граф: вхід images [1,3,224,224], пікселі в [0,1] (нормалізація ImageNet усередині). Виходи:
  probabilities [1,10]   - softmax
  cam [1,10,16,16]       - внесок кожного патча в логіт класу: голова лінійна над [CLS, середнє патчів],
                           тому частина логіта від патчів точно розкладається на суму по патчах (аналог CAM)
  ood_score [1]          - мінус відстань Махаланобіса до центру найближчого класу (більше = схоже на навчальні)
Статистики Махаланобіса - train v2r з аугментованими копіями (як в ood_compare.py).
Поріг - Юден на ID val + OOD tune (near+far), на оцінках самої ONNX-моделі.

Перевірка:
  - ONNX проти PyTorch на val і test;
  - OOD на ID test + OOD eval, як в ood_compare.py;
  - увесь конвеєр апки (app_pipeline.py: фон u2net -> найбільша кістка -> модель) на сирих фото з фоном:
    фото тестових екземплярів v2r (жодна кістка з фото не потрапила в train/val) і far_raw eval.

Запуск:  python tools/export_dinov2_onnx.py
Результат: CNN/results_yolo/app_export/ (model.onnx, u2net.onnx, labels.json, model-info.json, raw_check.csv)
"""
import os
import re
import sys
import json
import shutil
import hashlib
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import onnxruntime as ort
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "CNN"))
sys.path.insert(0, os.path.join(ROOT, "CNN", "overnight_testing"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ood_compare as oc  # noqa: E402
import exp9_dinov2_v2r as e9  # noqa: E402
import exp12_dino_sweep as e12  # noqa: E402
import app_pipeline as ap  # noqa: E402

CONFIG, SEED = "v2b_u8", 0
WEIGHTS = os.path.join(e12.OUT, f"{CONFIG}_s{SEED}", "weights", "best.pt")
OUT = os.path.join(ROOT, r"CNN\results_yolo\app_export")
RAW_DIRS = [os.path.join(ROOT, d) for d in ("not_prepared_images", "additional_Images")]
OPSET = 17
MAX_PROB_DIFF = 1e-3
MAX_OOD_DIFF = 1e-2


class Export(nn.Module):
    def __init__(self, net, means, prec):
        super().__init__()
        self.vit, self.head = net.backbone.net, net.head[1]
        self.register_buffer("mean", torch.tensor(e9.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(e9.STD).view(1, 3, 1, 1))
        self.register_buffer("means", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("prec", torch.tensor(prec, dtype=torch.float32))

    def forward(self, x):
        f = self.vit.forward_features((x - self.mean) / self.std)
        patches = f["x_norm_patchtokens"]
        feat = torch.cat([f["x_norm_clstoken"], patches.mean(1)], 1)
        d = feat[:, None] - self.means
        ood = -((d @ self.prec) * d).sum(-1).amin(1)
        side = int(patches.shape[1] ** 0.5)
        cam = (patches @ self.head.weight[:, -patches.shape[2]:].T).transpose(1, 2).reshape(1, -1, side, side)
        return self.head(feat).softmax(1), cam, ood


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_onnx(session, tensors):
    out = [session.run(None, {"images": t}) for t in tensors]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[2] for o in out])


def raw_stem(name):
    stem = re.sub(r"^(parsed_|yale_)", "", os.path.splitext(name)[0])
    return re.sub(r"_bone_\d+(_\d+)?$", "", stem)


def raw_test_photos():
    """Сирі фото, всі кістки з яких у test v2r: [(шлях, клас)]."""
    splits = defaultdict(set)
    for split in ("train", "val", "test"):
        for path, y in e9.items(split):
            splits[(raw_stem(os.path.basename(path)), y)].add(split)
    raw = {}
    for d in RAW_DIRS:
        for r, _, fs in os.walk(d):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg")):
                    raw.setdefault(os.path.splitext(f)[0], os.path.join(r, f))
    return [(raw[stem], y) for (stem, y), s in sorted(splits.items()) if s == {"test"} and stem in raw]


def main():
    os.makedirs(OUT, exist_ok=True)
    sets, y_test = oc.ood_sets()
    y_val = np.array([y for _, y in e9.items("val")])

    print("--- PyTorch: статистики Махаланобіса і еталонні виходи ---", flush=True)
    model = oc.DinoModel(WEIGHTS, CONFIG)
    tr_p, tr_y = oc.id_split("train", True)
    means, prec = oc.mahalanobis_stats(model(tr_p)[1], tr_y)
    ref = {}
    for name in ("ID_val", "ID_test"):
        logits, feats = model(sets[name])
        d = feats[:, None, :] - means[None]
        ref[name] = dict(probs=oc.softmax(logits), ood=-np.einsum("nkd,de,nke->nk", d, prec, d).min(1))

    net = model.net.cpu().eval()
    export = Export(net, means, prec).eval()
    onnx_path = os.path.join(OUT, "model.onnx")
    print("--- Експорт ONNX ---", flush=True)
    torch.onnx.export(export, torch.rand(1, 3, ap.INPUT_SIZE, ap.INPUT_SIZE), onnx_path, opset_version=OPSET,
                      dynamo=False, input_names=["images"], output_names=["probabilities", "cam", "ood_score"])
    del model, net, export
    torch.cuda.empty_cache()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    load = lambda paths: [ap.to_tensor(Image.open(p).convert("RGB")) for p in paths]  # noqa: E731
    out = {name: run_onnx(session, load(paths)) for name, paths in sets.items()}

    probs_val, ood_val = out["ID_val"]
    probs_test, ood_test = out["ID_test"]
    parity = {
        "images": len(probs_val) + len(probs_test),
        "top1AgreementWithPyTorch": float(np.mean(np.r_[probs_val.argmax(1) == ref["ID_val"]["probs"].argmax(1),
                                                         probs_test.argmax(1) == ref["ID_test"]["probs"].argmax(1)])),
        "maxProbabilityDiff": float(max(np.abs(probs_val - ref["ID_val"]["probs"]).max(),
                                        np.abs(probs_test - ref["ID_test"]["probs"]).max())),
        "maxOodScoreRelativeDiff": float(max(np.abs((ood_val - ref["ID_val"]["ood"]) / ref["ID_val"]["ood"]).max(),
                                             np.abs((ood_test - ref["ID_test"]["ood"]) / ref["ID_test"]["ood"]).max())),
    }
    print(json.dumps(parity, indent=2), flush=True)
    if (parity["top1AgreementWithPyTorch"] < 1 or parity["maxProbabilityDiff"] > MAX_PROB_DIFF
            or parity["maxOodScoreRelativeDiff"] > MAX_OOD_DIFF):
        raise SystemExit("[!] ONNX відрізняється від PyTorch більше, ніж дозволено.")

    tune = np.concatenate([out[f"{k}_tune"][1] for k in ("near", "far")])
    threshold = oc.youden_threshold(ood_val, tune)
    ok_test = probs_test.argmax(1) == y_test
    keep = ood_test >= threshold

    def rejected(scores):
        return float((scores < threshold).mean())

    eval_near_far = np.concatenate([out[f"{k}_eval"][1] for k in ("near", "far")])
    ys = np.r_[np.ones(len(ood_test)), np.zeros(len(eval_near_far))]
    metrics = {
        "valAccuracy": float((probs_val.argmax(1) == y_val).mean()),
        "testAccuracy": float(ok_test.mean()),
        "aurocNearFar": float(oc.oe.roc_auc_score(ys, np.r_[ood_test, eval_near_far])),
        "testAccepted": float(keep.mean()),
        "accuracyOnAccepted": float(ok_test[keep].mean()),
        "nearRejected": rejected(out["near_eval"][1]),
        "farRejected": rejected(out["far_eval"][1]),
        "farRawRejectedWithoutBackgroundRemoval": rejected(out["far_raw_eval"][1]),
    }

    print("--- Конвеєр апки на сирих фото ---", flush=True)
    pipe = ap.Pipeline()
    rows = []
    for kind, items in (("id_raw", raw_test_photos()), ("far_raw", [(p, -1) for p in sets["far_raw_eval"]])):
        for path, y in items:
            bone, count = pipe.largest_bone(path)
            row = {"set": kind, "file": os.path.relpath(path, ROOT), "class": e9.CLASSES[y] if y >= 0 else "", "bones": count}
            if bone is not None:
                p, s = run_onnx(session, [ap.to_tensor(bone)])
                row.update(predicted=e9.CLASSES[p[0].argmax()], probability=float(p[0].max()), ood_score=float(s[0]),
                           accepted=bool(s[0] >= threshold))
            rows.append(row)
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(OUT, "raw_check.csv"), index=False)
    raw["accepted"] = raw["accepted"].fillna(False).astype(bool)
    idr, far = raw[raw["set"] == "id_raw"], raw[raw["set"] == "far_raw"]
    found = idr[idr["bones"] > 0]
    correct = found["predicted"] == found["class"]
    metrics.update({
        "rawTestPhotos": len(idr),
        "rawTestNoBoneFound": int((idr["bones"] == 0).sum()),
        "rawTestAccuracy": float(correct.mean()),
        "rawTestAccepted": float(found["accepted"].mean()),
        "rawTestAccuracyOnAccepted": float(correct[found["accepted"]].mean()),
        "farRawPhotos": len(far),
        "farRawRejectedWithBackgroundRemoval": float((~far["accepted"]).mean()),
    })
    print(json.dumps(metrics, indent=2), flush=True)

    shutil.copy2(ap.U2NET, os.path.join(OUT, "u2net.onnx"))
    with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump(e9.CLASSES, fh, indent=2)
    info = {
        "model": "model.onnx",
        "sha256": sha256(onnx_path),
        "sourceWeights": os.path.relpath(WEIGHTS, ROOT).replace("\\", "/"),
        "architecture": "DINOv2 ViT-B/14, last 8 blocks fine-tuned, linear head on [CLS, mean of patch tokens]",
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "opset": OPSET,
        "input": {"name": "images", "shape": [1, 3, ap.INPUT_SIZE, ap.INPUT_SIZE], "dtype": "float32", "layout": "NCHW",
                  "range": "[0, 1], ImageNet mean/std normalization is inside the model"},
        "outputs": {
            "probabilities": {"name": "probabilities", "shape": [1, len(e9.CLASSES)], "meaning": "softmax, index -> labels.json"},
            "cam": {"name": "cam", "shape": [1, len(e9.CLASSES), 16, 16],
                    "meaning": "contribution of each 14x14 patch to the class logit; cam = max(0, cam[cls]) / max"},
            "oodScore": {"name": "ood_score", "shape": [1],
                         "meaning": "minus Mahalanobis distance to the nearest class mean; higher = more like training data"},
        },
        "ood": {"method": "Mahalanobis", "threshold": threshold, "rule": "known if ood_score >= threshold",
                "thresholdSelection": "Youden J on ID val + OOD tune (near + far)"},
        "backgroundRemoval": {"model": "u2net.onnx", "sha256": sha256(ap.U2NET), "input": "input.1", "output": "1959",
                              "size": ap.U2NET_SIZE, "mean": ap.U2NET_MEAN, "std": ap.U2NET_STD},
        "verification": {**parity, **metrics},
    }
    with open(os.path.join(OUT, "model-info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(f"[+] {OUT}", flush=True)


if __name__ == "__main__":
    main()
