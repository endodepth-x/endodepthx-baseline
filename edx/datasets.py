"""One training dataset for SCARED + Hamlyn + C3VD, built on EndoDAC's MonoDataset.

EndoDAC trains only on SCARED (SCAREDRAWDataset); its Hamlyn and C3VD classes are evaluation
loaders without neighbouring frames. ``EDXDataset`` keeps EndoDAC's SCARED behaviour and adds
the two other collections, so EndoDAC's Trainer can use it in place of SCAREDRAWDataset.

Split-file lines (``splits/endovis/*_files.txt`` written by ``edx.prepare``)::

    dataset2/keyframe1 15 l          SCARED, as in AF-SfMLearner / EndoDAC
    hamlyn/rectified01 15 l          Hamlyn left camera (image01)
    c3vd/cecum_t1_a 15 l             C3VD
"""
from __future__ import annotations

import os
import random
from functools import lru_cache

import numpy as np
import PIL.Image as pil
import torch
from torchvision import transforms

from .endodac import setup_endodac

setup_endodac()
from datasets.mono_dataset import MonoDataset  # noqa: E402  (EndoDAC)

# Normalised K used by EndoDAC for SCARED (datasets/scared_dataset.py).
SCARED_K = (0.82, 1.02, 0.5, 0.5)
# Same crops as EndoDAC's evaluation loaders (hamlyn_dataset.py for sequences > 13, c3vd_dataset.py).
HAMLYN_WIDE_CROP = (180, 0, 590, 288)
C3VD_CROP = (200, 180, 1150, 900)
# C3VD camera: cfhq190l_omnidirectional_values.txt (width height cx cy a0 ...) from the C3VD
# release; pinhole approximation f = a0, principal point = distortion centre.
C3VD_SIZE, C3VD_F, C3VD_C = (1350, 1080), 769.243600037458, (679.544839263292, 543.975887548343)


def _k4(fx, fy, cx, cy):
    return np.array([[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)


def _crop_k(f, c, size, crop):
    left, top, right, bottom = crop
    w, h = right - left, bottom - top
    return _k4(f[0] / w, f[1] / h, (c[0] - left) / w, (c[1] - top) / h)


@lru_cache(maxsize=None)
def hamlyn_k(seq_dir: str) -> np.ndarray:
    """Normalised K of a Hamlyn sequence from its intrinsics.txt and frame size."""
    v = [float(x) for x in open(os.path.join(seq_dir, "intrinsics.txt")).read().split()]
    first = sorted(os.listdir(os.path.join(seq_dir, "image01")))[0]
    w, h = pil.open(os.path.join(seq_dir, "image01", first)).size
    crop = HAMLYN_WIDE_CROP if int(seq_dir[-2:]) > 13 else (0, 0, w, h)
    return _crop_k((v[0], v[5]), (v[2], v[6]), (w, h), crop)


C3VD_K = _crop_k((C3VD_F, C3VD_F), C3VD_C, C3VD_SIZE, C3VD_CROP)


class EDXDataset(MonoDataset):
    """Same constructor and outputs as EndoDAC's SCAREDRAWDataset, for all three collections."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.K = _k4(*SCARED_K)

    def check_depth(self):
        return False

    # -- per-collection paths, crops and intrinsics
    def _parse(self, folder):
        coll = folder.split("/")[0] if folder.startswith(("hamlyn/", "c3vd/")) else "scared"
        return coll, folder.split("/", 1)[1] if coll != "scared" else folder

    def get_image_path(self, folder, frame_index):
        coll, seq = self._parse(folder)
        if coll == "scared":  # SCAREDRAWDataset.get_image_path, left camera
            part = "train" if int(seq[7]) < 8 else "test"
            return os.path.join(self.data_path, "scared", part, seq, "data", "left",
                                "frame_data{:06d}{}".format(frame_index - 1, self.img_ext))
        if coll == "hamlyn":
            return os.path.join(self.data_path, "hamlyn", seq, "image01", "{:010d}.jpg".format(frame_index))
        return os.path.join(self.data_path, "c3vd", seq, "{}_color.png".format(frame_index))

    def get_crop(self, folder):
        coll, seq = self._parse(folder)
        if coll == "hamlyn" and int(seq[-2:]) > 13:
            return HAMLYN_WIDE_CROP
        return C3VD_CROP if coll == "c3vd" else None

    def get_k(self, folder):
        coll, seq = self._parse(folder)
        if coll == "hamlyn":
            return hamlyn_k(os.path.join(self.data_path, "hamlyn", seq))
        return C3VD_K if coll == "c3vd" else self.K

    def get_color(self, folder, frame_index, side, do_flip):
        color = self.loader(self.get_image_path(folder, frame_index))
        crop = self.get_crop(folder)
        if crop is not None:
            color = color.crop(crop)
        if do_flip:
            color = color.transpose(pil.FLIP_LEFT_RIGHT)
        return color

    def __getitem__(self, index):
        # MonoDataset.__getitem__ parses SCARED folder names (folder[7]); this is the same item
        # without that parsing and with the K of the item's collection.
        inputs = {}
        do_color_aug = self.is_train and random.random() > 0.5
        do_flip = self.is_train and random.random() > 0.5
        folder, frame_index = self.filenames[index].split()[:2]
        frame_index = int(frame_index)

        for i in self.frame_idxs:
            inputs[("color", i, -1)] = self.get_color(folder, frame_index + i, None, do_flip)

        K_norm = self.get_k(folder)
        for scale in range(self.num_scales):
            K = K_norm.copy()
            K[0, :] *= self.width // (2 ** scale)
            K[1, :] *= self.height // (2 ** scale)
            inputs[("K", scale)] = torch.from_numpy(K)
            inputs[("inv_K", scale)] = torch.from_numpy(np.linalg.pinv(K))

        if do_color_aug:
            color_aug = transforms.ColorJitter(self.brightness, self.contrast, self.saturation, self.hue)
        else:
            color_aug = (lambda x: x)
        self.preprocess(inputs, color_aug)
        for i in self.frame_idxs:
            del inputs[("color", i, -1)]
            del inputs[("color_aug", i, -1)]
        return inputs
