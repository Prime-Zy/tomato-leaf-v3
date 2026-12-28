"""Tomato leaf v4: the highest PlantDoc accuracy we can reach without training on PlantDoc photos.

Three larger pretrained models are trained with the v2.0 losses, augmentation and epochs:
  bioclip  BioCLIP 2 ViT-L/14  224 px
  dinov2   DINOv2 ViT-L/14     322 px
  dinov3   DINOv3 ViT-L/16     320 px

  VARIANT "old_data"  the v2.0 training photos only
  VARIANT "all_data"  the same photos plus the new sets listed in v4_data.json
  VARIANT "team"      restructured, with the field photos taken from the team's full-size "master" dataset
                      and the extra field photos found there
  VARIANT "restructured"  all_data, with the v2.0 photos sorted: wrong labels removed, and the real
                      field photos moved out of the lab pool so that they are seen more often

Both variants train on the same cleaned old photos, so old_data against v2.0 shows the effect of
the model and all_data against old_data shows the effect of the new photos.

v4_data.json holds
  drop_old   v2.0 training photos that are copies of PlantDoc, Cameroon or web validation photos
  field_team  photos in the output of the tomato-master-pick kernel, used by "team" only
  mislabelled_old, repeats_old, field_old   used by "restructured" only
  web_val    web photos kept out of training; they choose the epoch and the ensemble
  extra      new training photos, already without copies of any test or validation photo
PlantDoc and Cameroon are scored once, after the ensemble has been chosen on web_val.
"""
import gzip
import itertools
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import torch

import run_v3 as v3

VARIANT = "all_data"
SMOKE_TEST = False
TRAIN_MODELS = ("bioclip", "dinov2", "dinov3")
SEED = 42
BLOCKS, FROZEN = 24, 12
# The base models have 12 blocks and a decay of 0.80. The square root keeps the same
# learning rate at the same relative depth in a 24-block model.
LAYER_DECAY = round(0.80 ** 0.5, 4)
WEB_PER_CLASS = 600  # web photos per class and epoch, on top of the v2.0 field share (816 of 2400)
FIELD_SHARE = 0.50  # "restructured" only; 0.34 in v2.0
TESTS = ("plan_doc", "FieldPlant_crop")

MODELS = {
    "bioclip": {"base": "bioclip", "size": 224, "timm": None},
    "dinov2": {"base": "dinov2", "size": 322, "timm": "vit_large_patch14_reg4_dinov2.lvd142m"},
    "dinov3": {"base": "dinov2", "size": 320, "timm": "vit_large_patch16_dinov3.lvd1689m"},
}


def patch_large(src, name, manifest_dir, data_json, variant):
    cfg = MODELS[name]
    src = v3.patch_training_script(src, cfg["base"], manifest_dir)
    if cfg["timm"]:
        src = v3.replace_once(src, 'MODEL_NAME = "vit_base_patch14_reg4_dinov2.lvd142m"', f'MODEL_NAME = "{cfg["timm"]}"')
        src = v3.replace_once(src, "img_size=IMG_SIZE, drop_path_rate=drop_path_rate)",
                              "img_size=IMG_SIZE, drop_path_rate=drop_path_rate)\n"
                              "        self.backbone.set_grad_checkpointing(True)")
        src = v3.replace_once(src, "IMG_SIZE = 224 ", f"IMG_SIZE = {cfg['size']} ")
    else:
        src = v3.replace_once(src, 'MODEL_ID = "hf-hub:imageomics/bioclip"', 'MODEL_ID = "hf-hub:imageomics/bioclip-2"')
        src = v3.replace_once(src, "if text_protos is not None else 512", "if text_protos is not None else 768")
    src = v3.replace_once(src, "FREEZE_BLOCKS = 6", f"FREEZE_BLOCKS = {FROZEN}")
    src = v3.replace_once(src, "LAYER_DECAY = 0.80", f"LAYER_DECAY = {LAYER_DECAY}")
    src = v3.replace_once(src, "lid = int(m.group(1)) if m else 11", f"lid = int(m.group(1)) if m else {BLOCKS - 1}")
    src = v3.replace_once(src, "(layer_decay ** (11 - lid))", f"(layer_decay ** ({BLOCKS - 1} - lid))")
    src = v3.replace_once(src, "lid, lr = 12, head_lr", f"lid, lr = {BLOCKS}, head_lr")

    # Half of the checkpoint score comes from the web photos, half from the v2.0 validation pools.
    src = v3.replace_once(
        src, "class RandomJPEGCompression:",
        f"with open({data_json!r}, encoding='utf-8') as f:\n    V4 = json.load(f)\n"
        "VAL_POOLS['val_web'] = V4['web_val']\n"
        "def v4_score(a):\n"
        "    rest = [v for k, v in a.items() if k != 'val_web']\n"
        "    return 0.5 * a['val_web'] + 0.5 * float(np.mean(rest))\n\n\n"
        "class RandomJPEGCompression:")
    src = v3.replace_once(src, "mean_acc = float(np.mean(list(accs.values())))", "mean_acc = v4_score(accs)")
    src = v3.replace_once(src, "s_mean = float(np.mean(list(s_accs.values())))",
                          "s_mean = v4_score(s_accs); print('  SWAD web validation', round(s_accs['val_web'], 4))")
    src = v3.replace_once(src, '    row["swad_mean_val_acc"] = None\n',
                          '    row["swad_mean_val_acc"] = None\n    print("  RAW web validation", round(accs["val_web"], 4))\n')
    if variant != "old_data":
        src = v3.replace_once(
            src, "class RandomJPEGCompression:",
            "for i, (name, recs) in enumerate(sorted(V4['extra'].items())):\n"
            "    DOM_TO_ID[name] = 6 + i\n"
            "    TRAIN_POOLS[name] = tag_dom(recs, name)\n"
            "    print(f'  Added {len(recs)} new photos from {name}')\n\n\n"
            "class RandomJPEGCompression:")
        src = v3.replace_once(
            src, "        dom_map = field_by_c_dom[c]\n",
            "        dom_map = field_by_c_dom[c]\n"
            "        web = dom_map.pop('NEW_Web', [])\n"
            f"        n_web = min({WEB_PER_CLASS}, int(len(web) * 2.5))\n"
            "        if web:\n"
            "            epoch_items.extend(web * (n_web // len(web)) + rng.sample(web, n_web % len(web)))\n"
            "        per_class_lab = per_class_budget - n_web\n")
        src = v3.replace_once(src, "rem_lab = max(0, per_class_budget - used_field)",
                              "rem_lab = max(0, per_class_lab - used_field)")
    if variant in ("restructured", "team"):
        src = v3.replace_once(src, "target_field = int(per_class_budget * 0.34)",
                              f"target_field = int(per_class_budget * {FIELD_SHARE})")
    if SMOKE_TEST:  # reach the weight averaging within the single epoch of a test run
        src = v3.replace_once(src, "if ep >= 5 and (step_i", "if ep >= 1 and (step_i")
        src = v3.replace_once(src, "if swad_sd is not None and ep >= 7:", "if swad_sd is not None and ep >= 1:")
    return src


class LargeModel(v3.CosineModel):
    def __init__(self, name):
        torch.nn.Module.__init__(self)
        cfg = MODELS[name]
        self.kind = cfg["base"]
        if self.kind == "bioclip":
            import open_clip
            self.visual = open_clip.create_model("ViT-L-14").visual
            dim, self.max_scale = 768, 32.0
        else:
            import timm
            self.backbone = timm.create_model(cfg["timm"], pretrained=False, num_classes=0, img_size=cfg["size"])
            dim, self.max_scale = self.backbone.num_features, 28.0
            self.feat_norm = torch.nn.LayerNorm(dim)
        self.prototypes = torch.nn.Parameter(torch.zeros(len(v3.CLASSES), dim))
        self.log_scale = torch.nn.Parameter(torch.zeros(()))


class ScaledViews(v3.Views):
    """The eight v2.0 views, scaled to the input size of the model."""

    def __init__(self, records, norm, size):
        super().__init__(records, norm, True)
        self.size = size

    def view(self, img, size):
        tf = v3.transforms.functional
        img = tf.resize(img, round(size * self.size / 224), v3.transforms.InterpolationMode.BICUBIC)
        return self.to_tensor(tf.center_crop(img, self.size))


@torch.no_grad()
def predict(model, records, norm, size, device, workers=4):
    """Class probabilities from the mean logits of the eight views."""
    model.eval()
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    out = []
    for x in v3.DataLoader(ScaledViews(records, norm, size), batch_size=16, num_workers=workers):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = net(x.flatten(0, 1).to(device))
        out.append(lg.float().cpu().numpy().reshape(*x.shape[:2], -1).mean(1))
    return v3.softmax(np.concatenate(out))


def choose_ensemble(val_probs, labels):
    """Equal-weight subset with the best web validation accuracy; more models win a tie."""
    best = None
    for n in range(len(val_probs), 0, -1):
        for names in itertools.combinations(sorted(val_probs), n):
            acc = float(v3.region_hits(np.mean([val_probs[m] for m in names], 0), labels).mean())
            print(f"WEBVAL {'+'.join(names):28s} {100 * acc:.2f}", flush=True)
            if best is None or acc > best[1]:
                best = names, acc
    return best[0]


def resolve_records(files, inputs):
    """{"owner/slug": {class: [paths]}} to training records, checking that every photo is there."""
    recs = [{"path": os.path.join(inputs.dataset(ds.split("/")[1]), p), "label": v3.VIRAL if c == "viral" else v3.IDX[c], "bbox": None}
            for ds, by_class in files.items() for c, paths in by_class.items() for p in paths]
    missing = [r["path"] for r in recs if not os.path.isfile(r["path"])]
    if missing:
        raise FileNotFoundError(f"{len(missing)} photos missing, for example {missing[0]}")
    return recs


def team_records(files, root="/kaggle/input", out="/tmp/master_pick"):
    """Unpack the photos saved by the tomato-master-pick kernel and return them as training records."""
    packed = next(os.path.join(d, "master_pick.zip") for d, _, fs in os.walk(root) if "master_pick.zip" in fs)
    with zipfile.ZipFile(packed) as z:
        z.extractall(out, [p for paths in files.values() for p in paths])
    return [{"path": os.path.join(out, p), "label": v3.VIRAL if c == "viral" else v3.IDX[c], "bbox": None}
            for c, paths in files.items() for p in paths]


def manifest_paths(files):
    return [f"/kaggle/input/datasets/{ds}/{p}" for ds, by_class in files.items() for ps in by_class.values() for p in ps]


def clean_manifest(manifest, drop):
    """Remove the listed photos from every v2.0 training set."""
    drop, out, seen = set(drop), {}, set()
    for key, recs in manifest.items():
        if key.startswith("TRAIN"):
            seen |= {r["path"] for r in recs} & drop
            recs = [r for r in recs if r["path"] not in drop]
        out[key] = recs
    if seen != drop:
        raise RuntimeError(f"{len(drop - seen)} photos to drop are not in the manifest")
    return out


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "timm>=1.0.20"], check=True)


def main(work="/kaggle/working", here=os.path.dirname(os.path.abspath(__file__))):
    v3.SMOKE_TEST = SMOKE_TEST
    os.environ["V3_RUN_SEED"] = str(SEED)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    install()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = "/tmp/base_v2"
    subprocess.run(["git", "clone", "-q", v3.BASE_REPO, base], check=True)
    subprocess.run(["git", "-C", base, "checkout", "-q", v3.BASE_COMMIT], check=True)
    name = "clean_multidomain_manifest_v1.json.gz"
    with gzip.open(os.path.join(base, "results/stage_d2_d3", name), "rt") as f:
        manifest = json.load(f)
    with open(os.path.join(here, "v4_data.json"), encoding="utf-8") as f:
        spec = json.load(f)
    inputs = v3.Inputs("/kaggle/input")
    data = {"web_val": resolve_records(spec["web_val"], inputs),
            "extra": {k: resolve_records(d, inputs) for k, d in spec["extra"].items()}}
    drop = set(spec["drop_old"])
    if VARIANT in ("restructured", "team"):
        data["extra"]["OLD_Field"] = (resolve_records(spec["field_old"], inputs) if VARIANT == "restructured"
                                      else team_records(spec["field_team"]))
        drop |= {*spec["mislabelled_old"], *spec["repeats_old"], *manifest_paths(spec["field_old"])}
    if SMOKE_TEST:
        data["web_val"] = data["web_val"][::8]
    data_json, manifest_dir = "/tmp/v4_resolved.json", "/tmp/v4_manifest"
    with open(data_json, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.makedirs(manifest_dir, exist_ok=True)
    with gzip.open(os.path.join(manifest_dir, name), "wt") as f:
        json.dump(clean_manifest(manifest, drop), f)

    tests = {"plan_doc": v3.plan_doc_records(inputs), "FieldPlant_crop": v3.fieldplant_records(inputs)}
    if SMOKE_TEST:
        tests = {k: r[::max(1, len(r) // 40)] for k, r in tests.items()}
    sets = {"web_val": data["web_val"], **tests}
    probs = {}
    for m in TRAIN_MODELS:
        cfg = MODELS[m]
        base_cfg = v3.BACKBONES[cfg["base"]]
        out = os.path.join(work, f"{m}_{VARIANT}")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(base, base_cfg["script"]), encoding="utf-8") as f:
            src = patch_large(f.read(), m, manifest_dir, data_json, VARIANT)
        with open(os.path.join(out, "train.py"), "w", encoding="utf-8") as f:
            f.write(src)
        if subprocess.run([sys.executable, "-u", "train.py"], cwd=out).returncode:
            print(f"FAILED {m}: training stopped, continuing with the other models", flush=True)
            continue
        model = LargeModel(m).to(device)
        model.load_state_dict(v3.load_state(os.path.join(out, base_cfg["ckpt"])))
        probs[m] = {k: predict(model, r, base_cfg["norm"], cfg["size"], device) for k, r in sets.items()}
        np.savez_compressed(os.path.join(work, f"probs_{m}_{VARIANT}.npz"), **probs[m])
        del model
        torch.cuda.empty_cache()

    if not probs:
        raise RuntimeError("No model finished training")
    labels = {k: [r["label"] for r in recs] for k, recs in sets.items()}
    with open(os.path.join(work, "scored_photos.json"), "w", encoding="utf-8") as f:
        json.dump({k: [[r["path"], r["label"]] for r in recs] for k, recs in sets.items()}, f)
    chosen = choose_ensemble({m: p["web_val"] for m, p in probs.items()}, labels["web_val"])
    for title, names in [("chosen " + "+".join(chosen), chosen)] + [(m, (m,)) for m in probs]:
        acc = {k: 100 * v3.region_hits(np.mean([probs[m][k] for m in names], 0), labels[k]).mean() for k in TESTS}
        print(f"RESULT {VARIANT} {title:36s}", *(f"{k}={a:.2f}" for k, a in acc.items()), flush=True)


if __name__ == "__main__":
    main()
