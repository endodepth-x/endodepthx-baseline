# Data you must NOT train on

EndoDepth-X participants train **only** on the train split of SCARED, Hamlyn and C3VD.
The pre-evaluation and test data below must not be used for training, and the test data must
not be used for model selection either (Participation Rules, rule 6). The baseline scripts in
this repository never extract them to disk.

## SCARED (whole keyframes, not only the frames listed in the split files)

| Role | Keyframes |
|---|---|
| Test | `dataset1/keyframe3`, `dataset2/keyframe4`, `dataset3/keyframe4`, `dataset4/keyframe4`, `dataset5/keyframe4`, `dataset6/keyframe4`, `dataset7/keyframe4` |
| Pre-evaluation | `dataset2/keyframe3`, `dataset3/keyframe3`, `dataset4/keyframe3`, `dataset5/keyframe3`, `dataset6/keyframe3`, `dataset7/keyframe3` |

Allowed for training: the 22 keyframes that appear in `scared/train_files.txt` (15,351 frames),
i.e. `dataset1/keyframe1-2`, `dataset2..7/keyframe1-2`, `dataset8/keyframe1-4`,
`dataset9/keyframe1-4`. Any other SCARED keyframe (for example `dataset1/keyframe4-5` of the
full release) is not part of the training split.

## Hamlyn (Endo-Depth-and-Motion rectified release)

| Role | Sequences |
|---|---|
| Test | `rectified24` |
| Pre-evaluation | `rectified23`, `rectified25`, `rectified26`, `rectified27` |

Allowed for training: `rectified01, 04, 05, 06, 08, 09, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22`.

## C3VD (v1)

| Role | Sequences |
|---|---|
| Test | `cecum_t4_b`, `desc_t4_a`, `sigmoid_t3_b`, `trans_t4_b` |
| Pre-evaluation | `cecum_t4_a`, `sigmoid_t3_a`, `trans_t4_a` |

Allowed for training: the other 15 sequences (`split == train` in `c3vd_split.csv`).

## Corrupted derivatives

**SCARED-C, Hamlyn-C and C3VD-C are out of bounds** for training and for model selection.
They corrupt the test splits and ship their ground truth.

## Machine-readable sources

- `scared/{train,val,test}_files.txt`: AF-SfMLearner `splits/endovis` at commit
  `53d01a41a8452bc0281cca5fcdee1aba1dc4cad3` (MIT, see `scared/LICENSE.AF-SfMLearner`).
  `val` = pre-evaluation keyframes, `test` = test keyframes.
- `hamlyn_split.csv`, `c3vd_split.csv`: EndoDepth-X official split tables
  (`preeval`/`val` = pre-evaluation, `test` = test).
