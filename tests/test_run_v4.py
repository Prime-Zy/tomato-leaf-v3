import ast
import copy
import json
import math
import os
import re
import zipfile

import numpy as np
import pytest
import torch

import test_run_v3 as t
import run_v3 as v3
import run_v4 as v4


@t.needs_v2
@pytest.mark.parametrize("name", list(v4.MODELS))
@pytest.mark.parametrize("variant", ["old_data", "all_data", "restructured", "team"])
def test_recipe_is_unchanged_apart_from_size_and_photos(name, variant):
    new = v4.patch_large(t.source(v4.MODELS[name]["base"]), name, "/manifest", "/tmp/data.json", variant)
    ast.parse(new)
    for setting in ("EPOCHS = 10", "BACKBONE_LR = 3.5e-5", "LABEL_SMOOTH = 0.08", "SUPCON_WEIGHT = 0.15"):
        assert setting in new
    assert f"IMG_SIZE = {v4.MODELS[name]['size']}" in new
    assert "FREEZE_BLOCKS = 12" in new and ("Added" in new) == (variant != "old_data")
    assert new.index("VAL_POOLS['val_web']") > new.index("VAL_POOLS = {")
    if variant != "old_data":
        assert new.index("Added") < new.index("def build_balanced_epoch_list")


@t.needs_v2
@pytest.mark.parametrize("web", [0, 100, 1000])
@pytest.mark.parametrize("variant, field", [("all_data", 816), ("restructured", 1200), ("team", 1200)])
def test_epoch_keeps_its_size_with_web_photos(web, variant, field):
    src = v4.patch_large(t.source("dinov2"), "dinov2", "/manifest", "/tmp/data.json", variant)
    body = src[src.index("def build_balanced_epoch_list"):]
    body = body[:body.index("return epoch_items") + len("return epoch_items")]
    pools = {"TRAIN_balanced_orig": 3000, "TRAIN_CCMT_Ghana": 500, "NEW_Web": web}
    scope = {"random": v3.random, "collections": v3.collections, "CLS_TO_IDX": v3.IDX, "BLIGHT_MERGED": -1, "VIRAL_MERGED": -3,
             "TRAIN_POOLS": {d: [{"label": c, "d": d} for c in range(9) for _ in range(n)] for d, n in pools.items()}}
    exec(body, scope)
    items = scope["build_balanced_epoch_list"](1)
    assert len(items) == 9 * 2400
    assert sum(r["d"] == "NEW_Web" for r in items) == 9 * min(600, int(2.5 * web))
    assert sum(r["d"] == "TRAIN_CCMT_Ghana" for r in items) == 9 * field


@t.needs_v2
@pytest.mark.parametrize("name", list(v4.MODELS))
def test_averaged_weights_fit_the_evaluation_model(name):
    """Build the training, weight averaging and inference models from the patched script and pass the weights along."""
    src = v4.patch_large(t.source(v4.MODELS[name]["base"]), name, "/manifest", "/tmp/data.json", "restructured")
    cls = "DGCosineBioCLIP" if name == "bioclip" else "DGCosineDINOv2"
    body = src[src.index(f"class {cls}"):]
    body = body[:body.index("\ndef ")]
    scope = {"nn": torch.nn, "F": torch.nn.functional, "torch": torch, "math": math, "re": re, "FREEZE_BLOCKS": 12,
             "IMG_SIZE": v4.MODELS[name]["size"], "MODEL_NAME": v4.MODELS[name]["timm"], "copy": copy}
    if name == "bioclip":  # open_clip cannot build on the meta device
        import open_clip
        visual = open_clip.create_model("ViT-L-14").visual
    else:
        import timm
        scope["timm"] = timm
    with torch.device("cpu" if name == "bioclip" else "meta"):
        exec(body, scope)
        if name == "bioclip":
            trained = scope[cls](visual, text_protos=torch.zeros(9, 768))
            averaged = scope[cls](copy.deepcopy(visual), text_protos=None, num_classes=9, freeze_blocks=0)
        else:
            trained = scope[cls](pretrained=False)
            averaged = scope[cls](scope["MODEL_NAME"], num_classes=9, pretrained=False, freeze_blocks=0)
        averaged.load_state_dict(trained.state_dict(), strict=True, assign=True)
        v4.LargeModel(name).load_state_dict(averaged.state_dict(), strict=True, assign=True)


def test_relative_depth_learning_rate_matches():
    assert v4.LAYER_DECAY ** 11 == pytest.approx(0.80 ** 5.5, rel=1e-2)


def test_clean_manifest_drops_only_listed_training_photos():
    m = {"TRAIN_a": [{"path": "x"}, {"path": "y"}], "HOLDOUT_b": [{"path": "x"}]}
    assert v4.clean_manifest(m, ["x"]) == {"TRAIN_a": [{"path": "y"}], "HOLDOUT_b": [{"path": "x"}]}
    with pytest.raises(RuntimeError):
        v4.clean_manifest(m, ["z"])


def test_ensemble_is_chosen_on_validation_accuracy():
    good, bad = np.eye(9), np.roll(np.eye(9), 1, 1) * 3
    assert v4.choose_ensemble({"a": good, "b": bad}, list(range(9))) == ("a",)
    assert v4.choose_ensemble({"a": good, "b": good}, list(range(9))) == ("a", "b")


def test_restructured_lists_do_not_overlap():
    with open(os.path.join(os.path.dirname(v4.__file__), "v4_data.json"), encoding="utf-8") as f:
        d = json.load(f)
    parts = [d["drop_old"], d["mislabelled_old"], d["repeats_old"], v4.manifest_paths(d["field_old"])]
    assert sum(map(len, parts)) == len(set().union(*parts))


def test_team_photos_are_unpacked_with_their_labels(tmp_path):
    (tmp_path / "in").mkdir()
    with zipfile.ZipFile(tmp_path / "in" / "master_pick.zip", "w") as z:
        z.writestr("healthy/a.jpg", b"a")
        z.writestr("mosaic_virus/b.jpg", b"b")
    recs = v4.team_records({"healthy": ["healthy/a.jpg"], "viral": ["mosaic_virus/b.jpg"]}, tmp_path / "in", tmp_path / "out")
    assert [r["label"] for r in recs] == [v3.IDX["healthy"], v3.VIRAL]
    assert all(os.path.isfile(r["path"]) for r in recs)
