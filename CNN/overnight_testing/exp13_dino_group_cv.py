"""
5-fold крос-валідація фінальної моделі DINOv2 ViT-B/14 (v2b_u8, exp12) на датасеті v2r.
Протокол той самий, що для YOLO11m у exp5_group_cv_v2.py:
  group  - усі фото одного запису GBIF/Yale в одному фолді (нові екземпляри); виняток - запис DOMINANT
           (119 зі 130 фото Monoclonius): він ділиться по фото, інакше в 4 фолдах класу немає в train
  random - стратифіковане випадкове розбиття по фото
Найкраща епоха вибирається за val, test-фолд використовується лише для підсумку. Сід навчання 0.

Запуск:  python exp13_dino_group_cv.py build            - лише зібрати фолди і перевірити на витік
         python exp13_dino_group_cv.py [group|random ...] - навчання (продовжує з місця зупинки) і підсумок
Фолди: datasets/cv5_v2r, результати: results_yolo/cv_v2r_dinov2/
"""
import os
import sys
import csv
import hashlib
from collections import defaultdict

import numpy as np

import exp5_group_cv_v2 as e5
import exp9_dinov2_v2r as e9
import exp12_dino_sweep as e12

CONFIG = "v2b_u8"
SEED = 0
DOMINANT = "Monoclonius/1056371072"
OUT = os.path.join(e9.ROOT, r"CNN\results_yolo\cv_v2r_dinov2")
e5.POOL = e9.DATA
e5.CV_ROOT = os.path.join(e9.ROOT, r"datasets\cv5_v2r")
e5.OUT = e12.OUT = OUT


def check(root, mode):
    place = defaultdict(set)
    counts = defaultdict(int)
    with open(os.path.join(root, "manifest.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            counts[r["split"]] += 1
            if mode == "group":
                place[r["group"]].add(r["split"])
            with open(os.path.join(root, r["split"], r["class"], r["file"]), "rb") as img:
                place[hashlib.md5(img.read()).hexdigest()].add(r["split"])
    leaks = [k for k, v in place.items() if len(v) > 1]
    print(f"{os.path.relpath(root, e5.CV_ROOT)}: {dict(counts)}, витоків: {len(leaks)}", flush=True)
    assert not leaks, leaks


def build(mode, files):
    group_of = {key: e5.group_key(*key, {"Monoclonius"}) if g == DOMINANT else g
                for key, g in e5.make_groups(files, mode).items()}
    fold_of = e5.assign_folds(group_of)
    roots = [e5.build_fold(mode, k, files, fold_of, group_of) for k in range(e5.K)]
    for root in roots:
        check(root, mode)
    return roots


def run_fold(mode, k, root):
    name = f"{mode}_fold{k}"
    e9.DATA = root
    e12.CONFIGS[name] = e12.CONFIGS[CONFIG]
    e12.run(name, SEED)
    z = np.load(os.path.join(OUT, f"{name}_s{SEED}", "probs.npz"))
    print(f">>> {name}: top1 {(z['test_p'].argmax(1) == z['test_y']).mean():.3f}", flush=True)
    return {"y": z["test_y"], "p": z["test_p"], "paths": z["test_files"].tolist()}


def main():
    args = sys.argv[1:]
    modes = [a for a in args if a != "build"] or ["group", "random"]
    os.makedirs(OUT, exist_ok=True)
    files = e5.collect_pool()
    print(f"Оригіналів у пулі: {len(files)}", flush=True)
    roots = {m: build(m, files) for m in modes}
    if "build" in args:
        return
    results = {m: [run_fold(m, k, root) for k, root in enumerate(roots[m])] for m in modes}
    e5.summarize(results, e9.CLASSES)


if __name__ == "__main__":
    main()
