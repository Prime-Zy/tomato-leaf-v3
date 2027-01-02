"""Tomato leaf v5: trained on the team's Tomato Leaf Master v3 dataset.

    python run_v5.py --name base --backbone vit_base_patch16_dinov3.lvd1689m --size 320

What differs from v4
  data    all 21 classes of the master dataset, cleaned with v5_data.json, plus the photos whose label is
          only known as "one of these classes" (loss = -log of the summed probability of those classes)
  --aux   field photos of other crops from PlantWild as extra classes, so that the model sees many more
          real backgrounds and lighting conditions
  photos are drawn per class, then per setting (web, field, lab), then per source
  weights are averaged over the training steps (EMA), so no epoch has to be picked

--fold K --init v5_NAME.pth measures something else: how well the model does on PlantDoc photos after also
learning from other PlantDoc photos. PlantDoc is cut into five parts by scene. Each run starts from a model that
never saw PlantDoc, trains on four parts (half of the photos it sees) and is scored on the fifth.
Those numbers must not be compared with the ones of models that never train on PlantDoc.

Validation uses the val folder only. The PlantDoc and Cameroon tests are read only with --test.
Accuracy counts the ten classes of the earlier versions, so the numbers can be compared with v4.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.v2 import functional as TF

TOMATO = ["bacterial_spot", "black_mold", "bushy_stunt_virus", "early_blight", "gray_leaf_spot", "gray_mold", "healthy",
          "late_blight", "leaf_miner", "leaf_mold", "magnesium_deficiency", "mosaic_virus", "nitrogen_deficiency",
          "potassium_deficiency", "powdery_mildew", "septoria_spot", "spider_mites", "spotted_wilt_virus",
          "target_spot", "verticillium_wilt", "yellow_leaf_curl"]
SCORED = ["bacterial_spot", "early_blight", "healthy", "late_blight", "leaf_mold", "mosaic_virus", "septoria_spot",
          "spider_mites", "target_spot", "yellow_leaf_curl"]
SCORED_ID = [TOMATO.index(c) for c in SCORED]
VIRUSES = ["mosaic_virus", "yellow_leaf_curl", "spotted_wilt_virus", "bushy_stunt_virus"]
GROUPS = {"virus_not_named": VIRUSES, "blight_early_or_late": ["early_blight", "late_blight"]}
SETTING_SHARE = {"web": 0.35, "field": 0.40, "lab": 0.25}
MAX_REPEAT = {"web": 4, "field": 3, "lab": 1}
OTHER_CLASS_WEIGHT = 0.4   # classes that are not scored are drawn less often
UNCERTAIN_SHARE = 0.05
# Models trained on part of these two sources still disagree with most of the labels of the other part
# (43% and 37% right, against 76 to 85% for the other large field sources), and leaving them out raised the
# accuracy on the other field photos from 73.1% to 77.2%. They are not used for training and reported on their own.
DOUBTFUL = ("vidyawaykule real images", "smartagrotech")


# --------------------------------------------------------------------------- photos
def find_dir(root, marker):
    for d, dirs, files in os.walk(root, followlinks=True):
        if marker in files or marker in dirs:
            return d
        if d.count(os.sep) - root.count(os.sep) > 7:
            dirs.clear()
    raise FileNotFoundError(marker)


def table_hash(rows):
    """Fingerprint of the photo table, so that a changed dataset version is noticed."""
    keys = ("file", "split", "class", "setting", "source", "labels_in_sources")
    return hashlib.sha256("\n".join(sorted(",".join(r[k] for k in keys) for r in rows)).encode()).hexdigest()


def load_records(root, clean):
    """Every photo of the dataset as {path, split, setting, source, labels}; labels is a list of class numbers."""
    drop, as_lab, out = set(clean["drop"]), set(clean["as_lab"]), defaultdict(list)
    with open(os.path.join(root, "metadata.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if "sha256" in clean and table_hash(rows) != clean["sha256"]:
        raise RuntimeError("The dataset has changed since its photos were checked for copies of the test photos")
    for r in rows:
        if r["file"] in drop:
            continue
        if r["split"] == "uncertain":
            names = GROUPS.get(r["class"]) or (re.split(r"[^a-z_]+", r["labels_in_sources"]) if r["class"] == "two_different_labels" else [])
        else:
            names = GROUPS.get(r["class"], [r["class"]])
        labels = [TOMATO.index(n) for n in names if n in TOMATO]
        if labels:
            out[r["split"]].append({"path": os.path.join(root, r["file"]), "labels": labels, "source": r["source"],
                                    "setting": "lab" if r["file"] in as_lab else r["setting"], "scene": r["scene_id"]})
    return out


def load_aux(root, clean):
    drop, out = set(clean["aux_drop"]), []
    folders = sorted(d for d in os.listdir(root) if not d.lower().startswith("tomato"))
    for i, d in enumerate(folders):
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")) and f"plantwild/images/{d}/{f}" not in drop:
                out.append({"path": os.path.join(root, d, f), "labels": [len(TOMATO) + i], "setting": "web", "source": "aux"})
    return out, folders


def plantdoc_folds(photos, n=5, seed=0):
    """Fold number of every photo. Photos of one scene stay together and every fold gets its share of each class."""
    scenes = defaultdict(list)
    for i, r in enumerate(photos):
        scenes[r["scene"]].append(i)
    order = sorted(scenes)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda s: -len(scenes[s]))
    count, fold = defaultdict(int), [0] * len(photos)
    for s in order:
        labels = [photos[i]["labels"][0] for i in scenes[s]]
        best = min(range(n), key=lambda f: (sum(count[f, c] for c in labels), sum(count[f, c] for c in range(len(TOMATO)))))
        for i, c in zip(scenes[s], labels):
            fold[i] = best
            count[best, c] += 1
    return fold


def cycle(pool, n, rng):
    """n photos from the pool, each used equally often."""
    n = int(n)
    return pool * (n // len(pool)) + rng.sample(pool, n % len(pool)) if pool else []


def by_source(pool, n, rng):
    """n photos, sources weighted by the square root of their size, so that a large one does not dominate."""
    groups = defaultdict(list)
    for r in pool:
        groups[r["source"]].append(r)
    total = sum(math.sqrt(len(g)) for g in groups.values())
    return [r for k in sorted(groups) for r in cycle(groups[k], round(n * math.sqrt(len(groups[k])) / total), rng)]


def epoch_photos(train, uncertain, aux, size, aux_share, rng):
    n_aux = int(size * aux_share) if aux else 0
    n_unc = int(size * UNCERTAIN_SHARE)
    pools = defaultdict(lambda: defaultdict(list))
    for r in train:
        pools[r["labels"][0]][r["setting"]].append(r)
    weight = {c: 1.0 if c in SCORED_ID else OTHER_CLASS_WEIGHT for c in pools}
    unit = (size - n_aux - n_unc) / sum(weight.values())
    out = []
    for c in sorted(pools):
        budget, left = unit * weight[c], 0.0
        picked = []
        for s in ("web", "field", "lab"):
            want = budget * SETTING_SHARE[s] + left
            n = min(want, MAX_REPEAT[s] * len(pools[c][s]))
            left = want - n
            picked += by_source(pools[c][s], n, rng) if n >= 1 else []
        out += picked
    out += cycle(uncertain, min(n_unc, len(uncertain)), rng)
    if n_aux:
        groups = defaultdict(list)
        for r in aux:
            groups[r["labels"][0]].append(r)
        out += [r for c in sorted(groups) for r in cycle(groups[c], round(n_aux / len(groups)), rng)]
    rng.shuffle(out)
    return out


# --------------------------------------------------------------------------- images
def open_rgb(path, side=640):
    with Image.open(path) as im:
        im.draft("RGB", (side, side))
        im = im.convert("RGB")
    im.thumbnail((side, side))
    return im


class CameraNoise:
    """Phone and web photo damage: small, blurred, recompressed or badly exposed photos."""

    def __call__(self, im):
        if random.random() < 0.25:
            w, h = im.size
            s = random.uniform(0.25, 0.7)
            im = im.resize((max(24, int(w * s)), max(24, int(h * s))), Image.BILINEAR).resize((w, h), Image.BICUBIC)
        if random.random() < 0.15:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.8)))
        if random.random() < 0.3:
            b = io.BytesIO()
            im.save(b, "JPEG", quality=random.randint(25, 85))
            im = Image.open(b).convert("RGB")
        return im


def train_transform(size, norm):
    return v2.Compose([
        v2.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=(0.7, 1.43), interpolation=InterpolationMode.BICUBIC),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(0.25),
        v2.RandomApply([v2.RandomRotation(25, interpolation=InterpolationMode.BILINEAR)], 0.3),
        v2.RandomApply([v2.ColorJitter(0.35, 0.35, 0.3, 0.04)], 0.8),
        v2.RandomGrayscale(0.03), CameraNoise(),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(*norm), v2.RandomErasing(0.2, scale=(0.02, 0.15))])


class TrainSet(Dataset):
    def __init__(self, photos, tf, n_classes):
        self.photos, self.tf, self.n_classes = photos, tf, n_classes

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        r = self.photos[i]
        y = torch.zeros(self.n_classes)
        y[r["labels"]] = 1
        return self.tf(open_rgb(r["path"])), y


class Views(Dataset):
    """Three zoom levels of the photo, each also mirrored."""

    def __init__(self, photos, size, norm):
        self.photos, self.size, self.norm = photos, size, norm

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        im, out = open_rgb(self.photos[i]["path"], 1024), []
        for zoom in (1.0, 1.15, 1.35):
            v = TF.center_crop(TF.resize(im, round(self.size * zoom), InterpolationMode.BICUBIC), self.size)
            v = TF.normalize(TF.to_dtype(TF.to_image(v), torch.float32, scale=True), *self.norm)
            out += [v, v.flip(-1)]
        return torch.stack(out)


# --------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, backbone, size, n_classes, pretrained=True, drop_path=0.2, checkpointing=False):
        super().__init__()
        if backbone.startswith("hf-hub:"):
            import open_clip
            self.kind = "clip"
            self.vit = (open_clip.create_model(backbone, force_image_size=size, force_patch_dropout=0.0) if pretrained
                        else open_clip.create_model("ViT-L-14", force_image_size=size)).visual
            self.vit.proj, self.vit.output_tokens = None, True
            self.vit.set_grad_checkpointing(checkpointing)
            self.norm = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            dim = self.vit.transformer.width if hasattr(self.vit.transformer, "width") else 1024
        else:
            import timm
            self.kind = "timm"
            self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=size, drop_path_rate=drop_path)
            self.vit.set_grad_checkpointing(checkpointing)
            self.norm = (tuple(self.vit.pretrained_cfg["mean"]), tuple(self.vit.pretrained_cfg["std"]))
            dim = self.vit.num_features
        self.head_norm = nn.LayerNorm(2 * dim)
        self.head = nn.Linear(2 * dim, n_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if self.kind == "clip":
            cls, patches = self.vit(x)
            patches = patches.mean(1)
        else:
            t = self.vit.forward_features(x)
            cls, patches = t[:, 0], t[:, self.vit.num_prefix_tokens:].mean(1)
        return self.head(F.dropout(self.head_norm(torch.cat([cls, patches], 1).float()), 0.2, self.training))


def param_groups(net, lr, head_lr, decay, wd=0.05):
    blocks = [int(m.group(1)) for n, _ in net.vit.named_parameters() if (m := re.search(r"(?:blocks|resblocks)\.(\d+)\.", n))]
    depth, groups = max(blocks) + 1, {}
    for n, p in net.named_parameters():
        if n.startswith("head"):
            scale, base = 1.0, head_lr
        else:
            m = re.search(r"(?:blocks|resblocks)\.(\d+)\.", n)
            after = bool(re.search(r"ln_post|vit\.norm\.|fc_norm", n))
            layer = int(m.group(1)) + 1 if m else depth + 1 if after else 0
            scale, base = decay ** (depth + 1 - layer), lr
        key = (base * scale, 0.0 if p.ndim < 2 or "token" in n or "embed" in n else wd)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": a, "max_lr": a, "weight_decay": b} for (a, b), ps in groups.items()]


def set_loss(logits, member, smooth=0.1):
    """Cross-entropy where the right answer may be any of the classes marked in member."""
    lp = F.log_softmax(logits.float(), 1)
    hit = torch.logsumexp(lp.masked_fill(member == 0, -1e4), 1)
    return -(1 - smooth) * hit - smooth * lp.mean(1)


def mix(x, y, rng):
    """CutMix on 35% of the batches, MixUp on 25%. Returns images and the second labels with their weight."""
    u = rng.random()
    if u > 0.6:
        return x, y, 1.0
    perm = torch.randperm(len(x), device=x.device)
    if u < 0.35:
        lam, (h, w) = rng.beta(1.0, 1.0), x.shape[2:]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        top, left = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        x = x.clone()
        x[:, :, top:top + ch, left:left + cw] = x[perm, :, top:top + ch, left:left + cw]
        return x, y[perm], 1 - ch * cw / (h * w)
    lam = rng.beta(0.4, 0.4)
    return x * lam + x[perm] * (1 - lam), y[perm], lam


@torch.no_grad()
def predict(net, photos, size, device, batch=16, workers=2):
    """Logits of the 21 tomato classes, shape (photos, views, 21)."""
    net.eval()
    out = []
    for x in DataLoader(Views(photos, size, net.norm), batch_size=batch, num_workers=workers):
        b, v = x.shape[:2]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = net(x.flatten(0, 1).to(device))
        out.append(lg[:, :len(TOMATO)].float().cpu().numpy().reshape(b, v, -1))
    return np.concatenate(out)


def scores(logits, photos):
    """Accuracy and log loss among the scored classes, for photos with one scored label."""
    keep = [i for i, r in enumerate(photos) if len(r["labels"]) == 1 and r["labels"][0] in SCORED_ID]
    z = logits[keep].mean(1)[:, SCORED_ID]
    y = np.array([SCORED_ID.index(photos[i]["labels"][0]) for i in keep])
    lp = z - np.logaddexp.reduce(z, 1, keepdims=True)
    return float((z.argmax(1) == y).mean()), float(-lp[np.arange(len(y)), y].mean()), len(y)


def val_report(logits, photos):
    out = {}
    for s in ("web", "field", "lab"):
        for name, doubtful in ((s, False), (s + "_doubtful", True)):
            k = [i for i, r in enumerate(photos) if r["setting"] == s and (r["source"] in DOUBTFUL) == doubtful]
            if k:
                out[name] = scores(logits[k], [photos[i] for i in k])
    return out


# --------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--aux", type=float, default=0.0, help="share of other-crop photos in an epoch")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--epoch-size", type=int, default=14000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-sources", nargs="*", default=DOUBTFUL, help="leave these sources out of training")
    ap.add_argument("--minutes", type=float, default=1e9, help="shorten the schedule to end within this time")
    ap.add_argument("--init", default="", help="file name of a trained model to start from")
    ap.add_argument("--fold", type=int, default=-1, help="train on the other PlantDoc parts and predict this one")
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--test", action="store_true", help="also save predictions for PlantDoc and Cameroon")
    ap.add_argument("--no-weights", action="store_true", help="random weights and few photos, for a code test")
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    a = ap.parse_args()
    t0 = time.time()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "v5_data.json"), encoding="utf-8") as f:
        clean = json.load(f)
    data = load_records(find_dir(a.input, "metadata.csv"), clean)
    aux, folders = load_aux(os.path.join(find_dir(a.input, "classes.txt"), "images"), clean) if a.aux else ([], [])
    for k in ("train", "uncertain"):
        data[k] = [r for r in data[k] if r["source"] not in a.skip_sources]
    if a.no_weights:
        data["val"] = data["val"][::100]
    n_classes = len(TOMATO) + len(folders)
    held_out, own = [], []
    if a.fold >= 0:
        part = plantdoc_folds(data["test_plantdoc"])
        held_out = [i for i, f in enumerate(part) if f == a.fold]
        own = [r for r, f in zip(data["test_plantdoc"], part) if f != a.fold]
    net = Net(a.backbone, a.size, n_classes, not a.no_weights, checkpointing=a.checkpointing).to(device)
    if a.init:
        saved = torch.load(os.path.join(find_dir(a.input, a.init), a.init), map_location="cpu", weights_only=True)
        missing = net.load_state_dict({k: v.float() for k, v in saved["model"].items()}, strict=False).missing_keys
        assert not [k for k in missing if k in dict(net.named_parameters())], missing
    ema = {k: v.detach().clone() for k, v in net.state_dict().items() if v.is_floating_point()}
    opt = torch.optim.AdamW(param_groups(net, a.lr, a.head_lr, a.layer_decay))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    tf = train_transform(a.size, net.norm)
    print(a.name, {k: len(v) for k, v in data.items()}, "other crops", len(aux), "classes", n_classes, flush=True)

    progress, step, start = 0.0, 0, time.time()
    for ep in range(1, a.epochs + 1):
        photos = epoch_photos(data["train"], data["uncertain"], aux, a.epoch_size // (2 if own else 1), a.aux, rng)
        if own:
            photos += cycle(own, a.epoch_size // 2, rng)
            rng.shuffle(photos)
        loader = DataLoader(TrainSet(photos, tf, n_classes), batch_size=a.batch, shuffle=False, num_workers=a.workers,
                            drop_last=True, pin_memory=device.type == "cuda", worker_init_fn=lambda w: random.seed(a.seed * 1000 + ep * 10 + w))
        per_step = 1 / (a.epochs * len(loader))
        net.train()
        t1 = time.time()
        losses, done = [], False
        for i, (x, y) in enumerate(loader):
            # The schedule follows whichever ends first: the planned steps or the time limit.
            progress = max(progress + per_step, (time.time() - start) / (60 * a.minutes))
            if progress >= 1 and i + 1 < len(loader):
                done = True
                break
            f = min(1.0, progress / 0.06) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))
            for g in opt.param_groups:
                g["lr"] = g["max_lr"] * f
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x, y2, lam = mix(x, y, nrng)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                lg = net(x)
            loss = (lam * set_loss(lg, y) + (1 - lam) * set_loss(lg, y2)).mean()
            scaler.scale(loss / a.accum).backward()
            losses.append(loss.detach())
            if (i + 1) % a.accum:
                continue
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            d = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                sd = net.state_dict()
                torch._foreach_lerp_(list(ema.values()), [sd[k] for k in ema], 1 - d)
        print(f"{a.name} epoch {ep} loss {torch.stack(losses).mean().item() if losses else 0:.3f} progress {progress:.2f} "
              f"photos/s {len(losses) * a.batch / (time.time() - t1):.0f} minutes {(time.time() - t0) / 60:.1f}", flush=True)
        if done:
            break
    net.load_state_dict(ema, strict=False)
    sets = {"val": data["val"]}
    if a.fold >= 0:
        sets = {"plantdoc": [data["test_plantdoc"][i] for i in held_out],
                "cameroon": [r for r in data["test_cameroon"] if len(r["labels"]) == 1]}
    elif a.test:
        sets.update(plantdoc=data["test_plantdoc"], cameroon=data["test_cameroon"])
        if a.no_weights:
            sets = {k: v if k == "val" else v[:4] for k, v in sets.items()}
    out = {k: predict(net, v, a.size, device, workers=a.workers).astype(np.float32) for k, v in sets.items()}
    if "val" in out:
        print(f"VAL {a.name}", *(f"{s}={100 * v[0]:.2f} loss={v[1]:.3f} n={v[2]}" for s, v in val_report(out["val"], data["val"]).items()), flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"logits_{a.name}.npz"), **out)
    with open(os.path.join(a.out, f"photos_{a.name}.json" if a.fold >= 0 else "photos.json"), "w", encoding="utf-8") as f:
        json.dump({k: [["/".join(r["path"].split("/")[-4:]), r["labels"], r["setting"], r["source"]] for r in v] for k, v in sets.items()}, f)
    if a.fold >= 0:
        print(f"DONE {a.name} minutes {(time.time() - t0) / 60:.1f}", flush=True)
        return
    torch.save({"model": {k: v.half().cpu() for k, v in ema.items()}, "tomato_classes": TOMATO, "other_classes": folders,
                "args": vars(a)}, os.path.join(a.out, f"v5_{a.name}.pth"))
    print(f"DONE {a.name} minutes {(time.time() - t0) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
