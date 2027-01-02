import json
import os
import random

import numpy as np
import torch

import run_v5 as v5

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def photo(c, setting, i, source="a"):
    return {"path": f"{c}{setting}{i}{source}", "labels": [v5.TOMATO.index(c)], "setting": setting, "source": source}


def test_set_loss_equals_cross_entropy_for_one_label_and_accepts_groups():
    z = torch.randn(5, 7)
    y = torch.arange(5)
    one = torch.nn.functional.one_hot(y, 7).float()
    assert torch.allclose(v5.set_loss(z, one, 0.0), torch.nn.functional.cross_entropy(z, y, reduction="none"), atol=1e-5)
    both = one.clone()
    both[:, 6] = 1
    p = z.softmax(1)
    assert torch.allclose(v5.set_loss(z, both, 0.0), -(p[range(5), y] + p[:, 6]).log(), atol=1e-5)


def test_epoch_balances_classes_and_limits_repeats():
    train = [photo("healthy", "lab", i) for i in range(5000)] + [photo("healthy", "web", i) for i in range(10)]
    train += [photo("mosaic_virus", "field", i) for i in range(100)] + [photo("leaf_miner", "field", i) for i in range(3000)]
    out = v5.epoch_photos(train, [], [], 2400, 0.0, random.Random(0))
    n = lambda c, s: sum(r["labels"][0] == v5.TOMATO.index(c) and r["setting"] == s for r in out)
    assert n("healthy", "web") == 40 and 900 < n("healthy", "lab") < 1000
    assert n("mosaic_virus", "field") <= 300 and n("leaf_miner", "field") < 450


def test_test_photos_never_reach_training(tmp_path):
    rows = ["file,split,class,setting,scene_id,source,labels_in_sources,versions_found,width,height,original_file"]
    rows += ["train/healthy/lab/a.jpg,train,healthy,lab,S1,x,healthy,1,9,9,o", "train/healthy/lab/b.jpg,train,healthy,lab,S2,x,healthy,1,9,9,o",
             "test_plantdoc/healthy/c.jpg,test_plantdoc,healthy,web,S3,x,healthy,1,9,9,o",
             "uncertain/two_different_labels/d.jpg,uncertain,two_different_labels,lab,S4,x,blight|healthy,1,9,9,o",
             "uncertain/virus_not_named/e.jpg,uncertain,virus_not_named,lab,S5,x,mosaic_virus,1,9,9,o"]
    (tmp_path / "metadata.csv").write_text("\n".join(rows))
    d = v5.load_records(str(tmp_path), {"drop": ["train/healthy/lab/b.jpg"], "as_lab": []})
    assert len(d["train"]) == 1 and len(d["test_plantdoc"]) == 1
    assert len(d["uncertain"][-1]["labels"]) == 4


def test_scores_use_only_the_ten_scored_classes():
    z = np.zeros((2, 1, 21), np.float32)
    z[0, 0, v5.TOMATO.index("leaf_miner")] = 9
    z[0, 0, v5.TOMATO.index("healthy")] = 5
    acc, _, n = v5.scores(z, [photo("healthy", "web", 0), photo("leaf_miner", "field", 1)])
    assert (acc, n) == (1.0, 1)


def test_clean_list_has_no_test_photos():
    with open(os.path.join(HERE, "v5_data.json"), encoding="utf-8") as f:
        clean = json.load(f)
    assert all(p.startswith(("train/", "uncertain/")) for p in clean["drop"]) and len(clean["aux_drop"]) == 614


def test_layer_learning_rates_grow_towards_the_head():
    net = v5.Net("vit_tiny_patch16_224", 32, 21, pretrained=False)
    lr = {id(p): g["lr"] for g in v5.param_groups(net, 1e-4, 1e-3, 0.8) for p in g["params"]}
    b = net.vit.blocks
    assert lr[id(net.vit.patch_embed.proj.weight)] < lr[id(b[0].attn.qkv.weight)] < lr[id(b[11].attn.qkv.weight)] < lr[id(net.head.weight)]
    assert len(lr) == len(list(net.parameters()))


def test_plantdoc_folds_keep_scenes_together_and_balance_classes():
    photos = [{**photo(c, "web", i), "scene": f"{c}{i // 3}"} for c in ("healthy", "late_blight") for i in range(90)]
    fold = v5.plantdoc_folds(photos)
    by_scene = {}
    for r, f in zip(photos, fold):
        by_scene.setdefault(r["scene"], set()).add(f)
    assert all(len(f) == 1 for f in by_scene.values()) and fold == v5.plantdoc_folds(photos)
    n = [sum(r["labels"][0] == v5.TOMATO.index("healthy") and f == k for r, f in zip(photos, fold)) for k in range(5)]
    assert max(n) - min(n) <= 3
