# EndoDepth-X baseline: EndoDAC on SCARED + Hamlyn + C3VD

Official baseline of the **EndoDepth-X** challenge (ISBI 2027): self-supervised monocular depth
with [EndoDAC](https://github.com/BeileiCui/EndoDAC), trained on the train splits of SCARED,
Hamlyn and C3VD together.

> ## Do not train on the test split
>
> | Collection | Test (forbidden for training and model selection) |
> |---|---|
> | SCARED (whole keyframes) | `dataset1/keyframe3`, `dataset2..7/keyframe4` |
> | Hamlyn | `rectified24` |
> | C3VD | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` |
>
> **SCARED-C, Hamlyn-C and C3VD-C are out of bounds** too (they corrupt the test split).
> The **train and val splits are allowed for any use**; the challenge's pre-evaluation
> leaderboard uses the val frames corrupted with the published degradations.
> Full list: [`splits/FORBIDDEN.md`](splits/FORBIDDEN.md). The scripts below never keep test
> data on disk: SCARED test keyframes are skipped when the zips are extracted, Hamlyn and C3VD
> test sequences are never downloaded or extracted.

## Quickstart (Linux, CUDA 12, e.g. a RunPod pod with a network volume on `/workspace`)

Requirements: an NVIDIA driver for CUDA 12, `git`, and `python3` with `venv`
(Ubuntu: `sudo apt-get install git python3-venv`; `setup_env.sh` installs `python3-venv` itself,
through `sudo` when not run as root).

```bash
cd /workspace && git clone <this repo> endodepthx-baseline && cd endodepthx-baseline
bash scripts/run_all.sh            # setup -> download -> prepare -> train -> evaluate
```

or step by step:

```bash
bash scripts/setup_env.sh && source .venv/bin/activate   # EndoDAC @22ec911, torch 2.4.1+cu124, weights
python -m edx.download all --root data/raw
python -m edx.prepare --raw data/raw --out data/prepared
python -m edx.train --data_path data/prepared --log_dir logs --model_name endodac_edx [--collections scared hamlyn]   # + any EndoDAC option
python -m edx.evaluate --data_path data/prepared --load_weights_folder logs/endodac_edx/models/weights_<best>
python -m edx.predict --load_weights_folder <weights> --collection scared --manifest <manifest_scared.csv> --output submission --metadata
```

Training works with whatever collections are prepared (`--collections scared hamlyn` to choose). If the Hamlyn SharePoint download fails, put the train (and val) `rectifiedNN.zip` files and
`calibration/NN/intrinsics.txt` (or the whole-folder `hamlyn_data.zip`) in `data/raw/hamlyn/`
and run `edx.prepare`.

### Google Drive quota

Google Drive often answers the C3VD files with *"Quota exceeded"*. The downloader then says so
and continues with the other collections: re-run later (finished files are skipped, partial
ones resume), or download the zips in a browser signed in to Google and drop them into
`data/raw/c3vd/`. A fallback that works from a headless GPU machine is an authenticated,
read-only [rclone](https://rclone.org/install/) remote (a throwaway Google account is fine):

```bash
# 0. install rclone on both machines: https://rclone.org/install/ (e.g. `sudo -v; curl https://rclone.org/install.sh | sudo bash`)
# 1. on a machine with a browser; sign in when the page opens
rclone authorize "drive" --drive-scope drive.readonly        # prints a token JSON
# 2. on the GPU machine: a remote named gdrive with that token (or use the interactive `rclone config`)
rclone config create gdrive drive scope drive.readonly token '<token JSON>'
# 3. fetch every Drive file of the collection through the remote
python -m edx.download c3vd --root data/raw --rclone-remote gdrive
# 4. delete the token when done
rclone config delete gdrive
```

With `--rclone-remote`, each Drive file is fetched with
`rclone backend copyid gdrive: <FILE_ID> <dest_dir>/ --drive-acknowledge-abuse` (the file IDs
are in `edx/download.py`); it works for `scared` too.

## Official splits

| Collection | Train | Val (allowed; pre-evaluation leaderboard) | Test (forbidden) | Source |
|---|---|---|---|---|
| SCARED | 22 keyframes, 15,351 frames (`splits/scared/train_files.txt`) | `dataset2..7/keyframe3` | `dataset1/keyframe3`, `dataset2..7/keyframe4` | AF-SfMLearner `splits/endovis` @53d01a4 (MIT) |
| Hamlyn | 17 sequences: 01, 04, 05, 06, 08, 09, 11, 12, 14-22 | 23, 25, 26, 27 | 24 | `splits/hamlyn_split.csv` (Endo-Depth-and-Motion rectified release) |
| C3VD | 15 sequences (`split == train`) | `cecum_t4_a`, `sigmoid_t3_a`, `trans_t4_a` | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` | `splits/c3vd_split.csv` |

SCARED cannot be split by archive (val and test keyframes sit inside `dataset1-7.zip`):
`edx.prepare` never writes the test keyframes (`dataset1/keyframe3`, `dataset2-7/keyframe4`)
and puts the val keyframes (`dataset2-7/keyframe3`) under `scared/val/`. Hamlyn and C3VD val
sequences go to `hamlyn/val/` and `c3vd/val/`. The baseline's train list is the official train
split minus the internal hold-outs; it does not train on val.

Internal validation (to check that training works, and for EndoDAC's per-epoch checkpoint
selection) uses one **train** sequence per collection, held out from training:
SCARED `dataset1/keyframe1` (photometric only, the mirror has no SCARED depth),
Hamlyn `rectified05`, C3VD `trans_t2_b` ([`splits/internal_val.md`](splits/internal_val.md)).

## What the code does

The repository is download scripts, a prepare step and three small hooks; training is EndoDAC's
own `Trainer` with its own options. EndoDAC is cloned at setup (it has no licence, so none of
its files are copied here) and is not modified.

| File | Role |
|---|---|
| `edx/download.py` | SCARED `dataset1-9.zip` (Drive mirror `13BsILXvoUpRarP63ViQuC7q3MYhHFOsH`), the 17 train + 4 val Hamlyn sequences + calibration (SharePoint `download.aspx` with the share's anonymous cookie), the 15 train + 3 val C3VD sequences + camera model (Drive). Never test sequences. Resumable; zips are tested before use; Drive quota errors are reported and skipped; `--rclone-remote` fetches Drive files through an authenticated rclone remote. |
| `edx/prepare.py` | Writes the layout EndoDAC's dataset classes read: `scared/train/datasetN/keyframeM/data/left/frame_dataXXXXXX.png` (`SCAREDRAWDataset`; mirror frame `<i>.jpg` = split index `i` = `frame_data{i-1}`; datasets 8-9 go to `scared/test/`, EndoDAC's folder name for them), `hamlyn/rectifiedNN/{image01,image02,depth01,depth02}` (`HamlynDataset`), `c3vd/<seq>/<i>_color.png, <i>_depth.tiff` (`C3VDDataset`). Writes `splits/endovis/{train,val,test}_files.txt` + `gt_depths.npz` next to the data. Deletes raw archives under `--raw`. |
| `edx/datasets.py` | `EDXDataset`: EndoDAC's `MonoDataset` for all three collections (frames 0, -1, +1 within a sequence; per-collection K). EndoDAC only has a SCARED training loader. |
| `edx/train.py` | EndoDAC's `train_end_to_end.py` plus hooks: `datasets.SCAREDRAWDataset -> EDXDataset`, split lists read from `<data_path>/splits/`, CPU `torch.load`. |
| `edx/evaluate.py` | AbsRel, SqRel, RMSE, RMSElog, a1-a3 with median scaling on the Hamlyn and C3VD hold-outs, using EndoDAC's `HamlynDataset`/`C3VDDataset` and `compute_errors`; writes JSON. |
| `edx/predict.py` | 16-bit PNG linear depth at input resolution, from a pre-evaluation (val) manifest or a folder (test-phase container layout, `ENDODEPTH_*` variables). |

Training data per epoch: SCARED 15,160 frames (train list minus the hold-out); Hamlyn and C3VD
all frames with both neighbours, long sequences evenly subsampled to at most 2,000 frames
(`--max_frames_per_sequence`, so Hamlyn `rectified08` with 14k frames does not dominate).
EndoDAC predicts at 256x320 (its depth head is tied to that size); use its defaults.

### Camera intrinsics

EndoDAC learns the intrinsics by default (`--learn_intrinsics True`), so K is only used with
`--learn_intrinsics False`. The values given to it:

- SCARED: EndoDAC's normalised K `(0.82, 1.02, 0.5, 0.5)` for every keyframe. For reference,
  the mirror's left-camera `KL` at 1280x1024 is `fx~fy` = 1035.3 (datasets 1-3), 1073.6
  (4-5), 1087.0 (6-7), i.e. `fx/w` 0.81-0.85, `fy/h` 1.01-1.06, with `cx/w` 0.45-0.47 and
  `cy/h` 0.50-0.51; datasets 8-9 ship no calibration in the mirror. Frames are 320x256
  (4x downsampled).
- Hamlyn: `calibration/NN/intrinsics.txt` of the release (rectified, `fx=fy`), divided by the
  image size; sequences 14-27 are 720x288 with black side bands and are cropped to columns
  180:590 as in EndoDAC's `HamlynDataset` (cx shifted accordingly).
- C3VD: the release models the CF-HQ190L colonoscope with an omnidirectional (Scaramuzza)
  model (`cfhq190l_omnidirectional_values.txt`: 1350x1080, centre (679.54, 543.98), a0 = 769.24).
  Pinhole approximation `fx = fy = a0`, principal point = distortion centre, then EndoDAC's
  C3VD crop `(200, 180, 1150, 900)`. EndoDAC's `c3vd_dataset.py` itself contains no K.

## Expected results

Reference numbers on the internal hold-outs will be added after the reference run on a 24 GB
GPU (EndoDAC defaults: 20 epochs, batch 8, lr 1e-4). They are a sanity check only; the
challenge ranks on the corrupted val (pre-evaluation leaderboard) and test frames.

## Tests

`pytest` builds a tiny synthetic SCARED/Hamlyn/C3VD fixture, runs `edx.prepare` on it (checking
that test keyframes/sequences are not kept, val ones go under `val/`, and raw archives are deleted), loads items of
each collection and runs one EndoDAC optimisation step on CPU with random weights.

## Licences and citation

Code in this repository: MIT (EndoDepth-X organizers). EndoDAC has no licence and is used from
its public repository, not redistributed. `splits/scared/*.txt` are AF-SfMLearner's split
lists (MIT, `splits/scared/LICENSE.AF-SfMLearner`). Each dataset keeps its own licence and terms
of use; download them from their providers.

If you use this baseline, cite the works it builds on:

- B. Cui et al., *EndoDAC: Efficient Adapting Foundation Model for Self-Supervised Depth Estimation from Any Endoscopic Camera*, MICCAI 2024.
- S. Shao et al., *Self-Supervised Monocular Depth and Ego-Motion Estimation in Endoscopy: Appearance Flow to the Rescue*, Medical Image Analysis 2022 (AF-SfMLearner).
- M. Allan et al., *Stereo Correspondence and Reconstruction of Endoscopic Data Challenge* (SCARED), arXiv:2101.01133, 2021.
- D. Recasens et al., *Endo-Depth-and-Motion: Reconstruction and Tracking in Endoscopic Videos Using Depth Networks and Photometric Constraints*, IEEE RA-L 2021 (Hamlyn rectified release).
- T. L. Bobrow et al., *Colonoscopy 3D Video Dataset with Paired Depth from 2D-3D Registration* (C3VD), Medical Image Analysis 2023.
