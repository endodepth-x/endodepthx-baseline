# Implementation details

## What the code does

The repository is download scripts, a prepare step and three small hooks; training is EndoDAC's
own `Trainer` with its own options. EndoDAC is cloned at setup (it has no licence, so none of
its files are copied here) and is not modified.

| File | Role |
|---|---|
| `edx/download.py` | SCARED `dataset1-9.zip` (Drive mirror `13BsILXvoUpRarP63ViQuC7q3MYhHFOsH`), the 17 train + 4 val Hamlyn sequences + calibration (SharePoint `download.aspx` with the share's anonymous cookie), the 15 train + 3 val C3VD sequences + camera model (Drive). Never test sequences. Resumable; zips are tested before use; Drive quota errors are reported and skipped; `--rclone-remote` fetches Drive files through an authenticated rclone remote. |
| `edx/prepare.py` | Writes the layout EndoDAC's dataset classes read: `scared/train/datasetN/keyframeM/data/left/frame_dataXXXXXX.png` (`SCAREDRAWDataset`; mirror frame `<i>.jpg` = split index `i` = `frame_data{i-1}`; datasets 8-9 go to `scared/test/`, EndoDAC's folder name for them), `hamlyn/rectifiedNN/{image01,image02,depth01,depth02}` (`HamlynDataset`), `c3vd/<seq>/<i>_color.png, <i>_depth.tiff` (`C3VDDataset`). Depth ground truth is written for train sequences only; val sequences go to `<collection>/val/` as RGB only. Writes `splits/endovis/{train,val,test}_files.txt` + `gt_depths.npz` next to the data. Deletes raw archives under `--raw`. |
| `edx/datasets.py` | `EDXDataset`: EndoDAC's `MonoDataset` for all three collections (frames 0, -1, +1 within a sequence; per-collection K). EndoDAC only has a SCARED training loader. |
| `edx/train.py` | EndoDAC's `train_end_to_end.py` plus hooks: `datasets.SCAREDRAWDataset -> EDXDataset`, split lists read from `<data_path>/splits/`, CPU `torch.load`. |
| `edx/evaluate.py` | AbsRel, SqRel, RMSE, RMSElog, a1-a3 with median scaling on the Hamlyn and C3VD hold-outs, using EndoDAC's `HamlynDataset`/`C3VDDataset` and `compute_errors`; writes JSON. |
| `edx/predict.py` | 16-bit PNG linear depth at input resolution, from a pre-evaluation (val) manifest or a folder (test-phase container layout, `ENDODEPTH_*` variables). |

Training data per epoch: SCARED 15,160 frames (train list minus the hold-out); Hamlyn and C3VD
all frames with both neighbours, long sequences evenly subsampled to at most 2,000 frames
(`--max_frames_per_sequence`, so Hamlyn `rectified08` with 14k frames does not dominate).
EndoDAC predicts at 256x320 (its depth head is tied to that size); use its defaults.

## Camera intrinsics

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

## Internal validation

Internal validation (to check that training works, and for EndoDAC's per-epoch checkpoint
selection) uses one **train** sequence per collection, held out from training:
SCARED `dataset1/keyframe1` (photometric only, the mirror has no SCARED depth),
Hamlyn `rectified05`, C3VD `trans_t2_b` ([`splits/internal_val.md`](splits/internal_val.md)).

## Tests

`pytest` builds a tiny synthetic SCARED/Hamlyn/C3VD fixture, runs `edx.prepare` on it (checking
that test keyframes/sequences are not kept, val ones go under `val/`, and raw archives are deleted), loads items of
each collection and runs one EndoDAC optimisation step on CPU with random weights.
