"""
OOD для моделей-кандидатів на v2r: YOLO11m, YOLO26m, DINOv2 ViT-B донавчений (4 блоки - exp9, 8 блоків - exp12) -
по 3 сіди і ансамблі.
Методи, OOD-набори, поділ OOD на tune/eval і пороги - як в ood_eval.py.
ID - val і test v2r (оригінали), банк для kNN / Mahalanobis - train v2r (з аугментованими копіями).
Ансамбль: MSP з середніх ймовірностей, решта оцінок - середнє оцінок членів.
95% довірчі інтервали AUROC - стратифікований бутстреп (ID test і OOD eval перевибираються окремо, BOOT повторів,
перцентилі). Повтори однакові для всіх методів, тому інтервал різниці з Mahalanobis парний.

Запуск:  python ood_compare.py
Результати: results_yolo/ood_compare/ (ood_compare_runs.csv - з інтервалами, ood_compare_summary.csv,
            ood_compare_auroc.png, ood_compare_ci.png, scores/ - оцінки кожного фото)
"""
import os
import sys
import random

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ood_eval as oe
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "overnight_testing"))
import exp9_dinov2_v2r as e9
import exp12_dino_sweep as e12

ROOT = oe.ROOT
DATA = e9.DATA
OUT = os.path.join(ROOT, r"CNN\results_yolo\ood_compare")
CLASSES = e9.CLASSES
BOOT = 2000
FINAL = "DINOv2 ViT-B ft, 8 blocks"
MODELS = {
    "YOLO11m": [os.path.join(ROOT, rf"CNN\results_yolo\gbif_compare\v2r_adamw_s{s}\weights\best.pt") for s in (0, 1, 2)],
    "YOLO26m": [os.path.join(ROOT, rf"CNN\results_yolo\gbif_compare\v2r_yolo26_adamw_s{s}\weights\best.pt") for s in (0, 1, 2)],
    "DINOv2 ViT-B ft": [os.path.join(e9.OUT, rf"dinov2_vitb14_ft_s{s}\weights\best.pt") for s in (0, 1, 2)],
    "DINOv2 ViT-B ft, 8 blocks": [os.path.join(e12.OUT, rf"v2b_u8_s{s}\weights\best.pt") for s in (0, 1, 2)],
}


class YoloModel(oe.Extractor):
    def __init__(self, weights):
        super().__init__(weights)
        self.order = [self.names.index(c) for c in CLASSES]

    def __call__(self, paths, batch=32):
        logits, feats = super().__call__(paths, batch)
        return logits[:, self.order], feats


class DinoModel:
    def __init__(self, weights, sweep_config=None):
        if sweep_config:
            self.net = e12.Classifier(e12.cfg(sweep_config))
            self.tf, self.feat = e12.transforms(e12.cfg(sweep_config)["res"])[1], self.net.backbone.features
        else:
            self.net = e9.Classifier()
            self.tf, self.feat = e9.EVAL_TF, self.v2_features
        self.net.to(e9.DEVICE).eval().load_state_dict(torch.load(weights, map_location=e9.DEVICE))

    def v2_features(self, x):
        f = self.net.backbone.forward_features(x)
        return torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)

    @torch.no_grad()
    def __call__(self, paths, batch=32):
        logits, feats = [], []
        for i in range(0, len(paths), batch):
            x = torch.stack([self.tf(oe.Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(e9.DEVICE)
            f = self.feat(x)
            logits.append(self.net.head(f).cpu())
            feats.append(f.cpu())
        return torch.cat(logits).numpy(), torch.cat(feats).numpy()


def id_split(split, with_aug=False):
    items = e9.items(split, with_aug)
    return [p for p, _ in items], np.array([y for _, y in items])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def mahalanobis_stats(tr_f, tr_y):
    means = np.stack([tr_f[tr_y == k].mean(0) for k in range(len(CLASSES))])
    centered = tr_f - means[tr_y]
    cov = centered.T @ centered / len(tr_f)
    cov = 0.5 * cov + 0.5 * np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
    return means, np.linalg.inv(cov)


def youden_threshold(id_val, ood_tune):
    fpr, tpr, thr = oe.roc_curve(np.r_[np.ones(len(id_val)), np.zeros(len(ood_tune))], np.r_[id_val, ood_tune])
    return float(thr[np.argmax(tpr - fpr)])


def ood_sets():
    sets = {}
    for split in ("val", "test"):
        sets["ID_" + split], y = id_split(split)
    ood = {kind: oe.files_in(os.path.join(oe.OOD, kind)) for kind in ("near", "far", "far_raw")}
    ood["far"] += oe.files_in(oe.UNKNOWN)
    recs = sorted({oe.record(x) for paths in ood.values() for x in paths})
    random.Random(0).shuffle(recs)
    tune = set(recs[:len(recs) // 2])
    for kind, p in ood.items():
        sets[f"{kind}_tune"] = [x for x in p if oe.record(x) in tune]
        sets[f"{kind}_eval"] = [x for x in p if oe.record(x) not in tune]
    return sets, y


def model_scores(model, sets):
    tr_p, tr_y = id_split("train", True)
    _, tr_f = model(tr_p)
    bank = tr_f / np.linalg.norm(tr_f, axis=1, keepdims=True)
    means, prec = mahalanobis_stats(tr_f, tr_y)
    out = {}
    for name, paths in sets.items():
        lg, ft = model(paths)
        out[name] = dict(probs=softmax(lg), s=oe.scores(lg, ft, bank, means, prec))
    return out


def boot_auroc(s_id, s_ood, w_id, w_ood):
    win = (s_id[:, None] > s_ood[None]) + 0.5 * (s_id[:, None] == s_ood[None])
    return np.einsum("bi,ij,bj->b", w_id, win, w_ood) / (len(s_id) * len(s_ood))


def evaluate(res, y_test):
    rows = []
    id_ok = res["ID_test"]["probs"].argmax(1) == y_test
    methods = list(res["ID_val"]["s"])
    rules = {}
    for m in methods:
        tune_ood = np.concatenate([res[f"{k}_tune"]["s"][m] for k in ("near", "far")])
        rules[m] = {"TPR95": float(np.quantile(res["ID_val"]["s"][m], 1 - oe.TARGET_TPR)),
                    "Youden": youden_threshold(res["ID_val"]["s"][m], tune_ood)}
    for kind in ("near", "far", "far_raw", "near+far"):
        ood = {m: np.concatenate([res[f"{k}_eval"]["s"][m] for k in (["near", "far"] if kind == "near+far" else [kind])])
               for m in methods}
        n_ood = len(ood[methods[0]])
        rng = np.random.default_rng(0)
        w_id = rng.multinomial(len(y_test), np.full(len(y_test), 1 / len(y_test)), BOOT)
        w_ood = rng.multinomial(n_ood, np.full(n_ood, 1 / n_ood), BOOT)
        boot = {m: boot_auroc(res["ID_test"]["s"][m], ood[m], w_id, w_ood) for m in methods}
        for m in methods:
            ys, ss = np.r_[np.ones(len(y_test)), np.zeros(n_ood)], np.r_[res["ID_test"]["s"][m], ood[m]]
            diff = boot[m] - boot["Mahalanobis"]
            row = {"method": m, "ood": kind, "n_ood": n_ood, "AUROC": oe.roc_auc_score(ys, ss),
                   "AUROC_lo": np.quantile(boot[m], 0.025), "AUROC_hi": np.quantile(boot[m], 0.975),
                   "diff_vs_Mahalanobis_lo": np.quantile(diff, 0.025), "diff_vs_Mahalanobis_hi": np.quantile(diff, 0.975),
                   "FPR@95TPR": oe.fpr_at_tpr(ys, ss, 0.95), "ID_test_acc": id_ok.mean()}
            for rule, t in rules[m].items():
                keep = res["ID_test"]["s"][m] >= t
                row.update({f"{rule}_threshold": t, f"{rule}_ID_accepted": keep.mean(), f"{rule}_OOD_rejected": (ood[m] < t).mean(),
                            f"{rule}_acc_accepted": id_ok[keep].mean() if keep.any() else np.nan})
            rows.append(row)
    return rows


def save_scores(res, name):
    os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)
    np.savez(os.path.join(OUT, "scores", name + ".npz"),
             **{f"{s}__{m}": v for s, r in res.items() for m, v in dict(probs=r["probs"], **r["s"]).items()})


def plot_ci(runs):
    df = runs[(runs["model"] == FINAL) & (runs["seed"] <= 0)]
    kinds, methods = ["near", "far", "far_raw", "near+far"], list(dict.fromkeys(df["method"]))
    fig, axes = plt.subplots(1, len(kinds), figsize=(16, 3.8), sharey=True)
    for ax, kind in zip(axes, kinds):
        for off, (variant, color) in zip((-0.15, 0.15), (("1 model", "#2a6fdb"), ("ensemble of 3", "#e07b39"))):
            d = df[(df["ood"] == kind) & (df["variant"] == variant) & (df["seed"] == (0 if variant == "1 model" else -1))]
            d = d.set_index("method").loc[methods]
            y = np.arange(len(methods)) + off
            ax.errorbar(d["AUROC"], y, xerr=[d["AUROC"] - d["AUROC_lo"], d["AUROC_hi"] - d["AUROC"]], fmt="o",
                        color=color, ms=5, lw=1.5, capsize=3, label="seed 0" if variant == "1 model" else variant)
        ax.set_title(kind); ax.set_xlim(0.5, 1); ax.grid(axis="x", color="#ddd", lw=0.6); ax.set_axisbelow(True)
        ax.set_yticks(range(len(methods)), methods); ax.invert_yaxis(); ax.set_xlabel("AUROC")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle(f"{FINAL}: AUROC with 95% bootstrap CI ({BOOT} resamples, ID = v2r test)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ood_compare_ci.png"), dpi=130); plt.close(fig)


def ensemble(members):
    out = {}
    for name in members[0]:
        probs = np.mean([m[name]["probs"] for m in members], 0)
        s = {k: np.mean([m[name]["s"][k] for m in members], 0) for k in members[0][name]["s"]}
        s["MSP"] = probs.max(1)
        out[name] = dict(probs=probs, s=s)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sets, y_test = ood_sets()
    print({k: len(v) for k, v in sets.items()}, flush=True)

    rows = []
    for family, weights in MODELS.items():
        members = []
        for seed, w in enumerate(weights):
            if not os.path.exists(w):
                print("skip", w)
                continue
            model = (DinoModel(w, "v2b_u8") if "8 blocks" in family else DinoModel(w) if "DINOv2" in family
                     else YoloModel(w))
            res = model_scores(model, sets)
            save_scores(res, f"{family}_s{seed}")
            members.append(res)
            rows += [dict(model=family, variant="1 model", seed=seed, **r) for r in evaluate(res, y_test)]
            print(family, seed, "done", flush=True)
            del model
            torch.cuda.empty_cache()
        if len(members) > 1:
            ens = ensemble(members)
            save_scores(ens, f"{family}_ensemble")
            rows += [dict(model=family, variant=f"ensemble of {len(members)}", seed=-1, **r)
                     for r in evaluate(ens, y_test)]
    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(OUT, "ood_compare_runs.csv"), index=False)
    plot_ci(df)
    ci = df[(df["model"] == FINAL) & (df["seed"] <= 0)]
    print(ci[["variant", "method", "ood", "AUROC", "AUROC_lo", "AUROC_hi", "diff_vs_Mahalanobis_lo",
              "diff_vs_Mahalanobis_hi"]].round(3).to_string(index=False))
    s = (df.drop(columns=["seed", "n_ood", "AUROC_lo", "AUROC_hi", "diff_vs_Mahalanobis_lo", "diff_vs_Mahalanobis_hi",
                          "TPR95_threshold", "Youden_threshold"])
         .groupby(["model", "variant", "method", "ood"], sort=False).mean().round(3).reset_index())
    s.to_csv(os.path.join(OUT, "ood_compare_summary.csv"), index=False)
    view = s[s["ood"].isin(["near", "far", "far_raw"])].pivot_table(index=["model", "variant", "method"], columns="ood",
                                                                    values="AUROC", sort=False)
    print(view.to_string())
    yd = s[s["ood"] == "near+far"][["model", "variant", "method", "Youden_ID_accepted", "Youden_OOD_rejected", "Youden_acc_accepted"]]
    print(yd.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(18, 0.45 * len(view) / 1 + 2), sharey=True)
    labels = [f"{a} | {b} | {c}" for a, b, c in view.index]
    for ax, kind in zip(axes, ("near", "far", "far_raw")):
        v = view[kind].to_numpy()[:, None]
        ax.imshow(v, cmap="Blues", vmin=0.5, vmax=1, aspect="auto")
        for i, x in enumerate(v[:, 0]):
            ax.text(0, i, f"{x:.3f}", ha="center", va="center", fontsize=8, color="white" if x > 0.8 else "#222")
        ax.set_xticks([0], [f"AUROC: {kind}"]); ax.set_yticks(range(len(labels)), labels, fontsize=8)
    fig.suptitle("OOD detection, AUROC (ID = v2r test)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ood_compare_auroc.png"), dpi=120); plt.close(fig)
