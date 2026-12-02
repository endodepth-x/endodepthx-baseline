"""Train EndoDAC on SCARED + Hamlyn + C3VD with EndoDAC's own Trainer and options.

    python -m edx.train --data_path data/prepared --log_dir logs [--collections scared hamlyn] [any EndoDAC option]

This is EndoDAC's ``train_end_to_end.py`` with three runtime hooks, no change to its files:

1. ``datasets.SCAREDRAWDataset`` -> ``edx.datasets.EDXDataset`` (adds Hamlyn and C3VD items);
2. the split lists are read from ``<data_path>/splits/endovis/`` (written by ``edx.prepare``)
   instead of EndoDAC's ``splits/endovis/``: train = official train split minus the internal
   hold-outs, val = hold-outs, "test" = Hamlyn hold-out frames with ``gt_depths.npz`` (the C3VD
   hold-out when Hamlyn is not prepared). EndoDAC
   evaluates on its test list after every epoch to keep the best checkpoint, so this keeps model
   selection on train-split data only (stock EndoDAC would use SCARED test keyframes);
3. ``torch.load`` maps tensors to the CPU when CUDA is not available.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from .endodac import setup_endodac


def _collection(line: str) -> str:
    return line.split("/")[0] if line.startswith(("hamlyn/", "c3vd/")) else "scared"


def patch_endodac(data_path: str, collections=("scared", "hamlyn", "c3vd")):
    """Apply the hooks and return EndoDAC's Trainer class. Train/val items of collections not in
    ``collections`` are dropped (the test list, i.e. the Hamlyn or C3VD hold-out used for
    checkpoint selection, is kept)."""
    root = setup_endodac()
    import datasets
    import trainer_end_to_end as te

    from .datasets import EDXDataset

    datasets.SCAREDRAWDataset = EDXDataset
    split_dir = os.path.join(os.path.abspath(data_path), "splits")
    endodac_splits = os.path.join(str(root), "splits")
    read = te.readlines

    def readlines(path):
        path = os.path.abspath(path)
        if path.startswith(endodac_splits):
            path = split_dir + path[len(endodac_splits):]
        lines = [line.strip() for line in read(path) if line.strip()]
        if not path.endswith("test_files.txt"):
            lines = [line for line in lines if _collection(line) in collections]
        return lines

    te.readlines = readlines
    te.splits_dir = split_dir
    if not torch.cuda.is_available() and not getattr(torch.load, "_edx", False):
        load = torch.load

        def cpu_load(*a, **k):
            k.setdefault("map_location", "cpu")
            return load(*a, **k)

        cpu_load._edx = True
        torch.load = cpu_load
    return te.Trainer


def random_seeds(seed):  # as in EndoDAC's train_end_to_end.py
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_options(argv=None):
    setup_endodac()
    from options import MonodepthOptions

    options = MonodepthOptions()
    repo = Path(__file__).resolve().parent.parent
    options.parser.set_defaults(data_path="data/prepared", log_dir="logs",
                                pretrained_path=str(repo / "third_party" / "EndoDAC" / "pretrained_model"))
    options.parser.add_argument("--collections", nargs="+", default=["scared", "hamlyn", "c3vd"],
                                choices=["scared", "hamlyn", "c3vd"],
                                help="collections to train on (only prepared ones are in the split lists)")
    return options.parser.parse_args(argv)


def main(argv=None):
    opts = parse_options(argv)
    split_file = Path(opts.data_path) / "splits" / "endovis" / "train_files.txt"
    if not split_file.exists():
        sys.exit(f"{split_file} not found: run `python -m edx.prepare` first")
    Trainer = patch_endodac(opts.data_path, opts.collections)
    random_seeds(314)
    trainer = Trainer(opts)
    trainer.train()


if __name__ == "__main__":
    main()
