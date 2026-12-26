"""Checks that need no GPU or images. Set V2_REPO to a clone of the original repository."""
import ast
import collections
import gzip
import json
import os
import random
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_v3 as v3

V2 = os.environ.get("V2_REPO", "/tmp/base_v2")
needs_v2 = pytest.mark.skipif(not os.path.isdir(V2), reason="original repository not cloned")


def source(bb):
    with open(os.path.join(V2, v3.BACKBONES[bb]["script"]), encoding="utf-8") as f:
        return f.read()


@needs_v2
@pytest.mark.parametrize("bb", list(v3.BACKBONES))
def test_patch_changes_only_seed_manifest_and_stop(bb):
    old, new = source(bb), v3.patch_training_script(source(bb), bb, "/manifest")
    ast.parse(new)
    changed = [l for l in new.splitlines() if l not in set(old.splitlines())]
    assert len(changed) == 6, changed
    assert new.index("torch.save({") < new.index("raise SystemExit(0)")
    for setting in ("EPOCHS = 10", "FREEZE_BLOCKS = 6", "BACKBONE_LR = 3.5e-5", "SEED = 42\n"):
        assert setting in new


@needs_v2
def test_validation_split_matches_v2():
    with gzip.open(os.path.join(V2, "results/stage_d2_d3/clean_multidomain_manifest_v1.json.gz"), "rt") as f:
        manifest = json.load(f)
    fn = next(n for n in ast.parse(source("bioclip")).body
              if isinstance(n, ast.FunctionDef) and n.name == "grouped_split_records")
    ns = {"collections": collections, "random": random, "OOD_LABEL": -2, "resolve_manifest_path": lambda p: p}
    exec(compile(ast.Module([fn], []), "v2", "exec"), ns)
    for key, frac in (("TRAIN_balanced_orig", 0.06), ("TRAIN_CCMT_Ghana", 0.15), ("TRAIN_SLIF_SriLanka", 0.15)):
        assert v3.grouped_val(manifest[key], frac) == ns["grouped_split_records"](manifest[key], frac, 42)[1]


def test_leaf_box_uses_height():
    assert v3.leaf_box(.5, .5, .2, .6)[3] == pytest.approx(.83)
    assert v3.leaf_box(.5, .5, .2, .6, legacy=True)[3] == pytest.approx(.61)


def test_greedy_soup_rejects_a_harmful_member():
    states = {n: {"w": torch.tensor([x])} for n, x in (("a", 1.0), ("b", 1.2), ("bad", 9.0))}
    soup, info = v3.greedy_soup(states, lambda s: -abs(float(s["w"]) - 1.1))
    assert set(info["members"]) == {"a", "b"} and float(soup["w"]) == pytest.approx(1.1)


def test_bootstrap_sign():
    old = {k: np.zeros(200) for k in v3.HOLDOUTS}
    new = {k: np.r_[np.ones(100), np.zeros(100)] for k in v3.HOLDOUTS}
    lo, hi = v3.paired_bootstrap(new, old, n=500)
    assert 0.4 < lo < 0.5 < hi < 0.6
