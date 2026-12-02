# Data you must NOT train on: the test split

EndoDepth-X participants may use the **train** and **val** splits of SCARED, Hamlyn and C3VD
for anything (training, fine-tuning, model selection). Only the **test** split below is
forbidden, for training and for model selection (Participation Rules, rule 6). The baseline
scripts never download the Hamlyn and C3VD test sequences and never extract the SCARED test
keyframes; the SCARED `datasetN.zip` archives, which contain them, are deleted by
`python -m edx.prepare` (unless `--keep_raw`).

The challenge's pre-evaluation leaderboard uses the **val** frames corrupted with the published
degradations, so the val data is allowed but is not a held-out estimate of the test score.

## SCARED (whole keyframes, not only the frames listed in the split files)

| Role | Keyframes |
|---|---|
| Test (forbidden) | `dataset1/keyframe3`, `dataset2/keyframe4`, `dataset3/keyframe4`, `dataset4/keyframe4`, `dataset5/keyframe4`, `dataset6/keyframe4`, `dataset7/keyframe4` |
| Val (allowed) | `dataset2/keyframe3`, `dataset3/keyframe3`, `dataset4/keyframe3`, `dataset5/keyframe3`, `dataset6/keyframe3`, `dataset7/keyframe3` |

Train: the 22 keyframes that appear in `scared/train_files.txt` (15,351 frames),
i.e. `dataset1/keyframe1-2`, `dataset2..7/keyframe1-2`, `dataset8/keyframe1-4`,
`dataset9/keyframe1-4`. Any other SCARED keyframe (for example `dataset1/keyframe4-5` of the
full release) is not part of the official splits.

## Hamlyn (Endo-Depth-and-Motion rectified release)

| Role | Sequences |
|---|---|
| Test (forbidden) | `rectified24` |
| Val (allowed) | `rectified23`, `rectified25`, `rectified26`, `rectified27` |

Train: `rectified01, 04, 05, 06, 08, 09, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22`.

## C3VD (v1)

| Role | Sequences |
|---|---|
| Test (forbidden) | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` |
| Val (allowed) | `cecum_t4_a`, `sigmoid_t3_a`, `trans_t4_a` |

Train: the other 15 sequences (`split == train` in `c3vd_split.csv`).

## Corrupted derivatives

**SCARED-C, Hamlyn-C and C3VD-C are out of bounds** for training and for model selection.
They corrupt the test splits and ship their ground truth.

## Machine-readable sources

- `scared/{train,val,test}_files.txt`: AF-SfMLearner `splits/endovis` at commit
  `53d01a41a8452bc0281cca5fcdee1aba1dc4cad3` (MIT, see `scared/LICENSE.AF-SfMLearner`).
  `val` = val keyframes, `test` = test keyframes.
- `hamlyn_split.csv`, `c3vd_split.csv`: EndoDepth-X official split tables
  (`train`, `val`, `test`).
