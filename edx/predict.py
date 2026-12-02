"""Write EndoDepth-X predictions: one single-channel 16-bit PNG of linear depth per image.

Pre-evaluation (manifest with columns frame_id, image_file, prediction_file)::

    python -m edx.predict --load_weights_folder W --collection scared \
        --manifest preeval/scared/manifest_scared.csv --output submission

writes ``submission/predictions/scared/<prediction_file>``. Folder mode (as in the test-phase
container; defaults come from ENDODEPTH_COLLECTION / ENDODEPTH_INPUT / ENDODEPTH_OUTPUT)::

    python -m edx.predict --load_weights_folder W --collection hamlyn --input /input --output /output

mirrors every image under ``--input`` to ``<output>/predictions/<collection>/<same path>.png``.
Depth is written at the input resolution, scaled per image so that its median is 10000 and
clipped to [1, 65535]: the scale is free (predictions are aligned to the ground truth before
scoring) and this keeps 16-bit precision for EndoDAC's small self-supervised depth values.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .evaluate import load_depth_model, predict_depth

MEDIAN_VALUE = 10000.0
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
METADATA = {
    "external_data": "No",
    "pretraining": "Depth Anything ViT-B/14 weights (via EndoDAC), ImageNet ResNet-18 (pose/intrinsics nets)",
    "restoration_module": "No",
}


def write_depth(model, size, device, src: Path, dst: Path):
    img = Image.open(src).convert("RGB")
    w, h = img.size
    x = torch.from_numpy(np.asarray(img.resize((size[1], size[0]), Image.LANCZOS), dtype=np.float32) / 255.0)
    depth = predict_depth(model, x.permute(2, 0, 1)[None].to(device), size)
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.clip(np.round(depth * (MEDIAN_VALUE / np.median(depth))), 1, 65535).astype(np.uint16)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--load_weights_folder", required=True)
    p.add_argument("--collection", default=os.environ.get("ENDODEPTH_COLLECTION"),
                   choices=["scared", "hamlyn", "c3vd"])
    p.add_argument("--manifest", type=Path, help="pre-evaluation manifest_<collection>.csv")
    p.add_argument("--input", type=Path, default=os.environ.get("ENDODEPTH_INPUT"),
                   help="image folder (folder mode), or base folder of manifest image_file paths")
    p.add_argument("--output", type=Path, default=os.environ.get("ENDODEPTH_OUTPUT", "predictions"))
    p.add_argument("--metadata", action="store_true", help="also write <output>/metadata.json")
    p.add_argument("--ai_tools", help="your declaration for metadata.json (rule 15), e.g. 'No' or what you used; "
                                      "required with --metadata")
    p.add_argument("--no_cuda", action="store_true")
    a = p.parse_args(argv)
    if a.metadata and not a.ai_tools:
        p.error("--metadata needs --ai_tools: declare whether you used AI tools (rule 15)")
    if not a.collection:
        p.error("--collection (or ENDODEPTH_COLLECTION) is required")
    device = torch.device("cuda" if torch.cuda.is_available() and not a.no_cuda else "cpu")
    model, size = load_depth_model(a.load_weights_folder, device)
    out_root = a.output / "predictions" / a.collection

    if a.manifest:
        base = a.input or a.manifest.parent
        with open(a.manifest, newline="") as f:
            jobs = [(base / r["image_file"], out_root / r["prediction_file"]) for r in csv.DictReader(f)]
    else:
        if a.input is None:
            p.error("--input (or ENDODEPTH_INPUT) is required without --manifest")
        jobs = [(s, out_root / s.relative_to(a.input).with_suffix(".png"))
                for s in sorted(a.input.rglob("*")) if s.suffix.lower() in IMAGE_EXT]
    for k, (src, dst) in enumerate(jobs):
        write_depth(model, size, device, src, dst)
        if k % 100 == 0:
            print(f"{k + 1}/{len(jobs)} {dst}", flush=True)
    if a.metadata:
        meta = dict(METADATA, ai_tools=a.ai_tools)
        (a.output / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(jobs)} depth maps to {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
