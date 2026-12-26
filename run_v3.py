"""Tomato leaf v3: raise the zero-leakage DINOv2 + BioCLIP result without changing
the training data, backbones, model size or training hyperparameters.

What is new compared with v2.0
  1. Two extra training runs per backbone. Only the data order and augmentation seed
     change; the train/validation split and every hyperparameter stay at the v2.0 values.
  2. The runs are averaged in weight space (greedy soup), so the final model has the
     same number of parameters as one v2.0 model. Membership is decided only on the
     training-domain validation pools, never on the five unseen holdouts.
  3. Eight-view test-time augmentation is used on all five holdouts. v2.0 used it on
     plan-doc only.
  4. The FieldPlant leaf crop is fixed. The v2.0 BioCLIP and M4 scripts computed the
     bottom edge from the box width instead of its height.

The v2.0 baseline is re-scored with the fixed crop in the same run, so the effect of
the crop fix is never counted as a model improvement.

Runs on Kaggle (2x T4, internet on). The original repository is cloned read-only.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import random
import re
import subprocess
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_REPO = "https://github.com/Ziad-irl/tomato-leaf-disease-classification"
BASE_COMMIT = "e43132e"
RELEASE = f"{BASE_REPO}/releases/download/v2.0"
SPLIT_SEED = 42
EXTRA_SEEDS = (1, 2)
SMOKE_TEST = False  # True: one tiny epoch and a few images, only to check that everything runs
IMG_SIZE = 224
CLASSES = ["bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_mold",
           "mosaic_virus", "septoria_spot", "spider_mites", "yellow_leaf_curl"]
IDX = {c: i for i, c in enumerate(CLASSES)}
BLIGHT, OOD, VIRAL = -1, -2, -3
CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
IMNET_NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HOLDOUTS = ("plan_doc", "FieldPlant_crop", "PlantWild", "Eng2026_E2", "Taiwan")

BACKBONES = {
    "bioclip": {
        "script": "scripts/stage_m3b_dg_bioclip/train_stage_m3b_bioclip.py",
        "ckpt": "best_stage_m3b_dg_bioclip.pth",
        "epoch_seed": "SEED + ep * 173",
        "stop_before": "base_model.load_state_dict(best_sd, strict=True)\nbase_model.eval()",
        "norm": CLIP_NORM,
    },
    "dinov2": {
        "script": "scripts/stage_m3_dg_dinov2/train_stage_m3_dinov2.py",
        "ckpt": "best_stage_m3_dg_dinov2_b14.pth",
        "epoch_seed": "SEED + ep * 151",
        "stop_before": "eval_model = DGCosineDINOv2(MODEL_NAME, num_classes=9, pretrained=False",
        "norm": IMNET_NORM,
    },
}


# --------------------------------------------------------------------------- training
def replace_once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match for {old!r}, found {src.count(old)}")
    return src.replace(old, new)


def patch_training_script(src, backbone, manifest_dir):
    """Vary only the run seed. SEED still controls the split and the initial weights."""
    cfg = BACKBONES[backbone]
    src = replace_once(src, 'find_input_dir("stage-d2-d3-data-integrity-audit")', repr(manifest_dir))
    src = replace_once(src, cfg["epoch_seed"], cfg["epoch_seed"].replace("SEED", "RUN_SEED"))
    src = replace_once(
        src, "optimizer = torch.optim.AdamW(",
        'RUN_SEED = int(os.environ["V3_RUN_SEED"])\n'
        "random.seed(RUN_SEED); np.random.seed(RUN_SEED)\n"
        "torch.manual_seed(RUN_SEED); torch.cuda.manual_seed_all(RUN_SEED)\n"
        "optimizer = torch.optim.AdamW(")
    if SMOKE_TEST:
        src = replace_once(src, "EPOCHS = 10\n", "EPOCHS = 1\n").replace("per_class_budget=2400", "per_class_budget=128")
    return replace_once(src, cfg["stop_before"], "raise SystemExit(0)\n" + cfg["stop_before"])


def train_member(backbone, seed, base_dir, work):
    cfg = BACKBONES[backbone]
    out = os.path.join(work, f"{backbone}_seed{seed}")
    ckpt = os.path.join(out, cfg["ckpt"])
    if os.path.isfile(ckpt):
        return ckpt
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(base_dir, cfg["script"]), encoding="utf-8") as f:
        src = patch_training_script(f.read(), backbone, os.path.join(base_dir, "results/stage_d2_d3"))
    script = os.path.join(out, "train.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run([sys.executable, "-u", "train.py"], cwd=out, check=True,
                   env={**os.environ, "V3_RUN_SEED": str(seed)})
    return ckpt


def released_checkpoint(backbone, work):
    name = BACKBONES[backbone]["ckpt"]
    path = os.path.join(work, "released", name)
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(f"{RELEASE}/{name}", path + ".part")
        os.replace(path + ".part", path)
    return path


# --------------------------------------------------------------------------- models
class CosineModel(nn.Module):
    """Inference form of the v2.0 DINOv2 and BioCLIP classifiers (same state-dict keys)."""

    def __init__(self, backbone):
        super().__init__()
        self.kind = backbone
        if backbone == "bioclip":
            import open_clip
            self.visual = open_clip.create_model("ViT-B-16").visual
            dim, self.max_scale = 512, 32.0
        else:
            import timm
            self.backbone = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False,
                                              num_classes=0, img_size=IMG_SIZE)
            dim, self.max_scale = self.backbone.num_features, 28.0
            self.feat_norm = nn.LayerNorm(dim)
        self.prototypes = nn.Parameter(torch.zeros(len(CLASSES), dim))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        f = self.visual(x) if self.kind == "bioclip" else self.feat_norm(self.backbone(x))
        scale = self.log_scale.exp().clamp(8.0, self.max_scale)
        return scale * F.linear(F.normalize(f, dim=-1), F.normalize(self.prototypes, dim=-1))


def load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return {k.replace("module.", ""): v for k, v in ckpt["model"].items()}


def average_states(states):
    out = {}
    for k, first in states[0].items():
        if first.is_floating_point():
            out[k] = (sum(s[k].double() for s in states) / len(states)).to(first.dtype)
        else:
            out[k] = first.clone()
    return out


def greedy_soup(states, score):
    """Add members in order of validation score; keep one only if the score does not drop."""
    solo = {n: score(s) for n, s in states.items()}
    order = sorted(solo, key=solo.get, reverse=True)
    chosen, best = [order[0]], solo[order[0]]
    for name in order[1:]:
        trial = score(average_states([states[n] for n in chosen + [name]]))
        if trial >= best:
            chosen, best = chosen + [name], trial
    return average_states([states[n] for n in chosen]), {"members": chosen, "val": best, "solo_val": solo}


# --------------------------------------------------------------------------- data
class Inputs:
    def __init__(self, root):
        self.dirs = []
        for r in (root, os.path.join(root, "datasets")):
            if not os.path.isdir(r):
                continue
            for d in sorted(os.listdir(r)):
                p = os.path.join(r, d)
                if not os.path.isdir(p) or d in ("datasets", "notebooks"):
                    continue
                if r.endswith("datasets"):
                    self.dirs += [os.path.join(p, s) for s in sorted(os.listdir(p)) if os.path.isdir(os.path.join(p, s))]
                else:
                    self.dirs.append(p)
        self.by_slug = {os.path.basename(p): p for p in self.dirs}

    def dataset(self, slug):
        if slug not in self.by_slug:
            raise FileNotFoundError(f"Kaggle dataset '{slug}' is not attached")
        return self.by_slug[slug]

    def resolve(self, manifest_path):
        _, slug, tail = manifest_path.split("/kaggle/input/datasets/", 1)[1].split("/", 2)
        return os.path.join(self.dataset(slug), tail)


def grouped_val(records, val_frac):
    """Validation half of the v2.0 grouped split (same seed, same order)."""
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in records:
        if not r.get("quarantine_flag", False) and r["label"] != OOD:
            groups[r["label"]][r["group_id"]].append(r)
    rng = random.Random(SPLIT_SEED)
    val = []
    for _, by_group in sorted(groups.items()):
        keys = sorted(by_group)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) >= 5 else 0
        chosen = set(keys[:n_val])
        for k in keys:
            if k in chosen:
                val += by_group[k]
    return val


def validation_pools(manifest):
    eng = manifest["TRAIN_Eng2026_E1_Target"]
    e1 = [r for r in eng if "images_e1" in r["path"].lower()]
    target = [r for r in eng if "images_e1" not in r["path"].lower()]
    return {
        "lab": grouped_val(manifest["TRAIN_balanced_orig"], 0.06),
        "ghana": grouped_val(manifest["TRAIN_CCMT_Ghana"], 0.15),
        "eng": grouped_val(e1, 0.15) + grouped_val(target, 0.15),
        "slif": grouped_val(manifest["TRAIN_SLIF_SriLanka"], 0.15),
        "sylhet": grouped_val(manifest["TRAIN_Sylhet_BD_Full"], 0.15),
    }


def plan_doc_records(inputs):
    recs = []
    for r, _, files in sorted(os.walk(inputs.dataset("plan-doc"))):
        folder = os.path.basename(r).lower().replace("_", "").replace("-", "").replace(" ", "")
        label = next((i for c, i in IDX.items() if c.replace("_", "") in folder), None)
        if label is None:
            label = next((IDX[c] for key, c in (("spider", "spider_mites"), ("yellow", "yellow_leaf_curl"),
                                                ("curl", "yellow_leaf_curl"), ("septoria", "septoria_spot"),
                                                ("mosaic", "mosaic_virus")) if key in folder), None)
        if label is not None:
            recs += [{"path": os.path.join(r, f), "label": label} for f in sorted(files)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return recs


def leaf_box(cx, cy, bw, bh, legacy=False):
    """YOLO box grown by 10%. legacy=True repeats the v2.0 bottom-edge bug."""
    return (max(0.0, cx - bw * 0.55), max(0.0, cy - bh * 0.55),
            min(1.0, cx + bw * 0.55), min(1.0, cy + (bw if legacy else bh) * 0.55))


def fieldplant_label(name):
    s = name.lower()
    if "tomato" not in s:
        return None
    for test, label in (("healthy" in s, IDX["healthy"]), ("mosaic" in s, IDX["mosaic_virus"]),
                        ("yellow" in s or "curl" in s, IDX["yellow_leaf_curl"]), ("blight" in s, BLIGHT),
                        ("bacterial" in s and "spot" in s, IDX["bacterial_spot"])):
        if test:
            return label
    return OOD


def fieldplant_records(inputs, legacy=False):
    root = inputs.dataset("fieldplant")
    yml = next(os.path.join(r, "data.yaml") for r, _, fs in os.walk(root) if "data.yaml" in fs)
    with open(yml, encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", text, re.S)
    if m:
        names = {i: p.strip().strip("'\"") for i, p in enumerate(m.group(1).split(",")) if p.strip()}
    else:
        names = {int(a): b.strip().strip("'\"") for a, b in re.findall(r"^\s*(\d+)\s*:\s*(.+)$", text, re.M)}
    labels = {i: fieldplant_label(n) for i, n in names.items()}
    recs, seen = [], set()
    for r, dirs, files in os.walk(root):
        dirs.sort()
        img_dir = os.path.join(os.path.dirname(r), "images")
        if os.path.basename(r).lower() != "labels" or not os.path.isdir(img_dir):
            continue
        for fn in sorted(f for f in files if f.endswith(".txt")):
            stem = os.path.join(img_dir, fn[:-4])
            img = next((stem + e for e in (".jpg", ".jpeg", ".png", ".JPG") if os.path.isfile(stem + e)), None)
            if img is None or img in seen:
                continue
            seen.add(img)
            with open(os.path.join(r, fn), errors="replace") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    label = labels.get(int(float(p[0])))
                    cx, cy, bw, bh = map(float, p[1:5])
                    if label is not None and label != OOD and bw > 0.03 and bh > 0.03:
                        recs.append({"path": img, "bbox": leaf_box(cx, cy, bw, bh, legacy), "label": label})
    return recs


def holdout_records(manifest, inputs, legacy_crop=False):
    def keep(key):
        return [{**r, "path": inputs.resolve(r["path"])} for r in manifest[key]
                if r["label"] >= 0 and not (key == "HOLDOUT_Eng2026_E2" and r.get("quarantine_flag", False))]
    return {
        "plan_doc": plan_doc_records(inputs),
        "FieldPlant_crop": fieldplant_records(inputs, legacy_crop),
        "PlantWild": keep("HOLDOUT_PlantWild"),
        "Eng2026_E2": keep("HOLDOUT_Eng2026_E2"),
        "Taiwan": keep("HOLDOUT_Taiwan"),
    }


# --------------------------------------------------------------------------- inference
def green_crop(img, pad=0.12):
    small = img.copy()
    small.thumbnail((256, 256))
    a = np.asarray(small, dtype=np.float32)
    exg = 2 * a[..., 1] - a[..., 0] - a[..., 2]
    ys, xs = np.where(exg > np.percentile(exg, 60))
    if len(xs) < 25:
        return img
    (w, h), (hs, ws) = img.size, exg.shape
    y1, y2 = int(ys.min() * h / hs), int((ys.max() + 1) * h / hs)
    x1, x2 = int(xs.min() * w / ws), int((xs.max() + 1) * w / ws)
    py, px = int(pad * (y2 - y1 + 1)), int(pad * (x2 - x1 + 1))
    box = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
    return img if box[2] - box[0] < 32 or box[3] - box[1] < 32 else img.crop(box)


class Views(Dataset):
    """Returns the v2.0 M4 views of an image: one view, or all eight."""

    def __init__(self, records, norm, tta):
        self.records, self.tta = records, tta
        self.to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*norm)])

    def __len__(self):
        return len(self.records)

    def view(self, img, size):
        img = transforms.functional.resize(img, size, transforms.InterpolationMode.BICUBIC)
        return self.to_tensor(transforms.functional.center_crop(img, IMG_SIZE))

    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(r["path"]) as im:
            side = 1024 if r.get("bbox") else 512
            im.draft("RGB", (side, side))
            im = im.convert("RGB")
        if r.get("bbox"):
            w, h = im.size
            x1, y1, x2, y2 = r["bbox"]
            im = im.crop((max(0, round(x1 * w)), max(0, round(y1 * h)), min(w, round(x2 * w)), min(h, round(y2 * h))))
        im.thumbnail((512, 512))
        if not self.tta:
            return self.view(im, 256)[None]
        v = [self.view(im, s) for s in (224, 256, 288)] + [self.view(green_crop(im), 256)]
        return torch.stack([t for x in v for t in (x, x.flip(-1))])


@torch.no_grad()
def predict(model, records, norm, device, tta=False, workers=4):
    """Per-view logits, shape (images, views, classes)."""
    model.eval()
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    out = []
    for x in DataLoader(Views(records, norm, tta), batch_size=32 if tta else 128, num_workers=workers):
        b, v = x.shape[:2]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = net(x.flatten(0, 1).to(device))
        out.append(lg.float().cpu().numpy().reshape(b, v, -1))
    return np.concatenate(out)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# --------------------------------------------------------------------------- scoring
def pool_accuracy(logits, labels):
    pred = logits.argmax(-1)
    merged = {BLIGHT: (IDX["early_blight"], IDX["late_blight"]), VIRAL: (IDX["mosaic_virus"], IDX["yellow_leaf_curl"])}
    return float(np.mean([p in merged[y] if y in merged else p == y for p, y in zip(pred, labels)]))


def region_hits(probs, labels):
    """Top-1 hits on images with an exact label, as in the v2.0 five-region table."""
    labels = np.asarray(labels)
    exact = labels >= 0
    return (probs[exact].argmax(-1) == labels[exact]).astype(float)


def five_region_mean(hits):
    return float(np.mean([hits[k].mean() for k in HOLDOUTS]))


def paired_bootstrap(new, old, n=5000, seed=0):
    """95% interval of the five-region mean difference, resampling images within regions."""
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    for k in HOLDOUTS:
        d = new[k] - old[k]
        for start in range(0, n, 500):
            idx = rng.integers(0, len(d), (min(500, n - start), len(d)))
            total[start:start + len(idx)] += d[idx].mean(1)
    return [float(x) for x in np.percentile(total / len(HOLDOUTS), [2.5, 97.5])]


# --------------------------------------------------------------------------- pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--work", default="/kaggle/working")
    args, _ = ap.parse_known_args()
    os.makedirs(args.work, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        import open_clip  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)

    base_dir = "/tmp/base_v2"
    if not os.path.isdir(base_dir):
        subprocess.run(["git", "clone", "-q", BASE_REPO, base_dir], check=True)
        subprocess.run(["git", "-C", base_dir, "checkout", "-q", BASE_COMMIT], check=True)
    with gzip.open(os.path.join(base_dir, "results/stage_d2_d3/clean_multidomain_manifest_v1.json.gz"), "rt") as f:
        manifest = json.load(f)

    inputs = Inputs(args.input)
    holdouts = holdout_records(manifest, inputs)
    legacy = fieldplant_records(inputs, legacy=True)
    counts = {k: sum(r["label"] >= 0 for r in v) for k, v in holdouts.items()}
    print("Holdout images with an exact label:", counts)
    expected = {"plan_doc": 743, "FieldPlant_crop": 413, "PlantWild": 1881, "Eng2026_E2": 1324, "Taiwan": 314}
    if counts != expected:
        raise RuntimeError(f"Holdouts differ from v2.0: expected {expected}")
    val = {k: [{**r, "path": inputs.resolve(r["path"])} for r in v] for k, v in validation_pools(manifest).items()}

    if SMOKE_TEST:
        def few(recs):
            return recs[::max(1, len(recs) // 40)]
        holdouts, val = {k: few(v) for k, v in holdouts.items()}, {k: few(v) for k, v in val.items()}
        legacy = few(legacy)

    logits, soups = collections.defaultdict(dict), {}
    for bb, cfg in BACKBONES.items():
        model = CosineModel(bb).to(device)

        def score(state):
            model.load_state_dict(state)
            return float(np.mean([pool_accuracy(predict(model, recs, cfg["norm"], device).mean(1),
                                                [r["label"] for r in recs]) for recs in val.values()]))

        released = load_state(released_checkpoint(bb, args.work))
        model.load_state_dict(released)
        for k, recs in holdouts.items():
            logits[f"{bb}_v2"][k] = predict(model, recs, cfg["norm"], device, tta=True)
        logits[f"{bb}_v2"]["FieldPlant_legacy"] = predict(model, legacy, cfg["norm"], device)

        states = {"seed42_released": released}
        for s in EXTRA_SEEDS:
            states[f"seed{s}"] = load_state(train_member(bb, s, base_dir, args.work))
        soup, soups[bb] = greedy_soup(states, score)
        print(f"{bb} soup:", json.dumps(soups[bb]))
        torch.save({"model": soup, "classes": CLASSES, **soups[bb]}, os.path.join(args.work, f"v3_{bb}.pth"))
        model.load_state_dict(soup)
        for k, recs in holdouts.items():
            logits[f"{bb}_v3"][k] = predict(model, recs, cfg["norm"], device, tta=True)
        del model
        torch.cuda.empty_cache()

    for name, by_region in logits.items():
        np.savez_compressed(os.path.join(args.work, f"logits_{name}.npz"), **by_region)
    report(logits, holdouts, legacy, soups, args.work)


def report(logits, holdouts, legacy, soups, work):
    labels = {k: [r["label"] for r in v] for k, v in holdouts.items()}
    ONE_VIEW = slice(2, 3)  # the 256 px, unflipped view inside the eight

    def probs(name, region, tta):
        return softmax(logits[name][region][:, slice(None) if tta else ONE_VIEW].mean(1))

    def hits(names, all_tta):
        # v2.0 protocol: eight views on plan-doc, one view elsewhere
        return {k: region_hits(np.mean([probs(n, k, all_tta or k == "plan_doc") for n in names], 0), labels[k])
                for k in HOLDOUTS}

    table = {
        "v2.0 DINOv2": hits(["dinov2_v2"], False),
        "v2.0 BioCLIP": hits(["bioclip_v2"], False),
        "v2.0 ensemble": hits(["dinov2_v2", "bioclip_v2"], False),
        "v2.0 ensemble, 8 views everywhere": hits(["dinov2_v2", "bioclip_v2"], True),
        "v3 DINOv2": hits(["dinov2_v3"], True),
        "v3 BioCLIP": hits(["bioclip_v3"], True),
        "v3 ensemble, v2.0 views": hits(["dinov2_v3", "bioclip_v3"], False),
        "v3 ensemble": hits(["dinov2_v3", "bioclip_v3"], True),
    }
    old_crop = {**table["v2.0 ensemble"], "FieldPlant_crop": region_hits(
        np.mean([softmax(logits[f"{b}_v2"]["FieldPlant_legacy"].mean(1)) for b in BACKBONES], 0),
        [r["label"] for r in legacy])}
    table = {"v2.0 ensemble, original crop (published 69.55%)": old_crop, **table}

    base, new = table["v2.0 ensemble"], table["v3 ensemble"]
    diff = five_region_mean(new) - five_region_mean(base)
    lo, hi = paired_bootstrap(new, base)
    with open(os.path.join(work, "v3_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "five_region_mean", *HOLDOUTS])
        for name, h in table.items():
            row = [round(100 * five_region_mean(h), 2), *(round(100 * h[k].mean(), 2) for k in HOLDOUTS)]
            w.writerow([name, *row])
            print(f"{name:50s}", *(f"{x:6.2f}" for x in row))
    summary = {"primary_comparison": "v3 ensemble minus v2.0 ensemble, both with the fixed crop",
               "gain_points": round(100 * diff, 2), "ci95_points": [round(100 * lo, 2), round(100 * hi, 2)],
               "soups": soups}
    with open(os.path.join(work, "v3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
