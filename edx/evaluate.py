"""Depth metrics on the internal Hamlyn and C3VD hold-outs (train split only).

    python -m edx.evaluate --data_path data/prepared --load_weights_folder logs/endodac/models/weights_19 \
        --out logs/endodac/internal_val.json

Uses EndoDAC's own evaluation loaders (HamlynDataset, C3VDDataset) and error function, with the
protocol of its evaluate_depth.py: per-image median scaling, depth clipped to [1e-3, 150] mm
(Hamlyn) or [1e-3, 100] mm (C3VD).
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np
import torch

from . import splits
from .endodac import setup_endodac

MAX_DEPTH = {"hamlyn": 150.0, "c3vd": 100.0}
MIN_DEPTH = 1e-3


def load_depth_model(weights_folder, device, lora_rank=4, lora_type="dvlora",
                     residual_block_indexes=(2, 5, 8, 11), include_cls_token=True):
    setup_endodac()
    import models.endodac as endodac

    model = endodac.endodac(backbone_size="base", r=lora_rank, lora_type=lora_type, image_shape=(224, 280),
                            pretrained_path=None, residual_block_indexes=list(residual_block_indexes),
                            include_cls_token=include_cls_token)
    state = torch.load(f"{weights_folder}/depth_model.pth", map_location="cpu")
    size = (int(state.get("height", 256)), int(state.get("width", 320)))
    model.load_state_dict({k: v for k, v in state.items() if k in model.state_dict()})
    return model.to(device).eval(), size


@torch.no_grad()
def predict_depth(model, image, size, min_depth=0.1, max_depth=150.0):
    """image: 1x3xHxW in [0, 1] already resized to ``size``. Returns depth at that size."""
    from utils.layers import disp_to_depth

    _, depth = disp_to_depth(model(image)[("disp", 0)], min_depth, max_depth)
    return depth[0, 0].cpu().numpy()


def evaluate(model, size, data_path, collection, sequence, device, stride=1):
    setup_endodac()
    from datasets.c3vd_dataset import C3VDDataset
    from datasets.hamlyn_dataset import HamlynDataset
    from utils.utils import compute_errors

    cls = HamlynDataset if collection == "hamlyn" else C3VDDataset
    ds = cls(f"{data_path}/{collection}", size[0], size[1], [0], 4, is_train=False)
    key = int(sequence[-2:]) if collection == "hamlyn" else sequence
    ds.scans = [s for s in ds.scans if s["sequence"] == key][::stride]
    if not ds.scans:
        return None
    errors = []
    for i in range(len(ds)):
        item = ds[i]
        gt = np.asarray(item["depth_gt"], dtype=np.float32)
        pred = predict_depth(model, item[("color", 0, 0)][None].to(device), size)
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        mask = (gt > MIN_DEPTH) & (gt < MAX_DEPTH[collection])
        if mask.sum() == 0:
            continue
        g, p = gt[mask], pred[mask]
        p = p * np.median(g) / np.median(p)
        p = np.clip(p, MIN_DEPTH, MAX_DEPTH[collection])
        errors.append(compute_errors(g, p))
    names = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
    mean = np.array(errors).mean(0)
    return {"sequence": sequence, "frames": len(errors), **{n: float(v) for n, v in zip(names, mean)}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", default="data/prepared")
    p.add_argument("--load_weights_folder", required=True)
    p.add_argument("--out", default=None, help="JSON output (default <weights>/internal_val.json)")
    p.add_argument("--stride", type=int, default=1, help="evaluate every n-th frame")
    p.add_argument("--no_cuda", action="store_true")
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.no_cuda else "cpu")
    model, size = load_depth_model(a.load_weights_folder, device)
    results = {}
    for coll in ("hamlyn", "c3vd"):
        r = evaluate(model, size, a.data_path, coll, splits.HOLDOUT[coll], device, a.stride)
        results[coll] = r
        print(coll, json.dumps(r) if r else "hold-out not prepared, skipped")
    out = a.out or f"{a.load_weights_folder}/internal_val.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
