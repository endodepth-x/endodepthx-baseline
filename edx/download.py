"""Download the EndoDepth-X training collections.

    python -m edx.download {scared,hamlyn,c3vd,all} --root data/raw

* SCARED  - ``dataset1.zip`` ... ``dataset9.zip`` from a public Google Drive mirror
            (folder 13BsILXvoUpRarP63ViQuC7q3MYhHFOsH). They hold whole datasets, including
            the test keyframes; ``python -m edx.prepare`` extracts the train and val keyframes
            only and then deletes the zips.
* Hamlyn  - the 17 train and 4 val ``rectifiedNN.zip`` and their ``calibration/NN`` files from
            the public Endo-Depth-and-Motion SharePoint share.
* C3VD    - the 15 train and 3 val sequences (Google Drive, one zip per sequence) and the camera
            model (kept for reference; the pinhole K derived from it is in edx/datasets.py).

Test sequences are never downloaded. Hamlyn and C3VD archives include depth ground truth;
``edx.prepare`` keeps it for train sequences only (for supervised training) and drops it for val. The val split is allowed data (the challenge's
pre-evaluation leaderboard uses its frames corrupted with the published degradations).

Google Drive often answers popular files (C3VD) with a "Quota exceeded" page. The script then
says so and goes on with the other files; re-run later (finished files are skipped, partial
ones resume) or download those zips in a browser and drop them into ``<root>/c3vd/``.
Training works with whatever collections are prepared.

Quota fallback that does not need a browser on the GPU machine: an authenticated, read-only
rclone remote (any Google account, a throwaway one is fine)::

    rclone authorize "drive" --drive-scope drive.readonly      # on a machine with a browser
    rclone config create gdrive drive scope drive.readonly token '<json printed above>'
    python -m edx.download c3vd --root data/raw --rclone-remote gdrive

Every Drive file is then fetched with ``rclone backend copyid gdrive: <FILE_ID> <dest_dir>/
--drive-acknowledge-abuse``. Delete the token afterwards (``rclone config delete gdrive``).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

import requests

from . import splits

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")

SCARED_DRIVE = {
    "dataset1.zip": "1NfnoaombQ6aQC9AFVlOLkCjNigbGFJEX",
    "dataset2.zip": "1YSTROzEHC7sXuwLknmCgT8PDnj2tUToM",
    "dataset3.zip": "1LN-cd1jw3xivMyBxaTcf18fmhj9tU_DR",
    "dataset4.zip": "1njcWISXlvYoB4e7HaDUgg3ASebOciVjP",
    "dataset5.zip": "1qtSYudBv080iNxK52S5zNcS9_gJ4VOdn",
    "dataset6.zip": "1mHKQWaaOZEH85vF9wDWH981v7ZCsk2wn",
    "dataset7.zip": "1R5ynCctVtjqKqUVPwMD3XwkK6AJ6aK9D",
    "dataset8.zip": "1Yl8SLS_IfuK1SG1Sp-HB8HCMM91CxjqT",
    "dataset9.zip": "1LuJH96vUOBc4hQXG2wJLrA3-gAVK7nhD",
}
# C3VD v1 (durrlab.github.io/C3VD), train and val sequences (never test).
C3VD_DRIVE = {
    "cecum_t1_a": "14o6_4GQLZWx5dQq2L_drzmN_rlCT7Yhr",
    "cecum_t1_b": "1z3AHdnBH_YoCMnnTfDa8SNPQYIsvaBO3",
    "cecum_t2_a": "13XhJIev9memFtwUf_dnjJ7o8z6O_c-xW",
    "cecum_t2_b": "1ykYtQGiFesev5QLfz_avYuQ5a7Zs8kgF",
    "cecum_t2_c": "1tNoBLpPbrQexKlnOKMK2peERn9Rj_9Dp",
    "cecum_t3_a": "1Uw8uCRRDm_RrgkccGbiBXZHf9P-THM2Q",
    "sigmoid_t1_a": "19VGDuZ73OWNwM8eIgDkkZYBPJPQ5BD91",
    "sigmoid_t2_a": "16epAys428g9vBQgm611TElMyAXORo7rH",
    "trans_t1_a": "1urFuVo8ZalwPmsXEZg3xzhuqhpgWV8hw",
    "trans_t1_b": "1hyjmd7vn86McE1nUnYCzvOm8LlyHLYwt",
    "trans_t2_a": "1ylZWWtVlXfDx9dhPIeWJ1HqDHJZ3QKdH",
    "trans_t2_b": "1vru228_TEgxT3aS90CmvOWsMB0RLnAxn",
    "trans_t2_c": "12YpowbP6zhoO_Qx9UBwhfRLXNJN1EAu4",
    "trans_t3_a": "1B4aeZfAqmUJgWr8e-2YAibUe4er30ncr",
    "trans_t3_b": "1ZpbYcDVP-sCTjjQrDc303olFgsr2nA5J",
    # val
    "cecum_t4_a": "1FC-dR__0LVb7WH02KpUx9TZVvvvN-Gyx",
    "sigmoid_t3_a": "1ZRU2KuHoc2XCbKSY_A1S-7BxEfKf9xPr",
    "trans_t4_a": "18qzXMifS54jAx29yROKXXxxZg0qo-iTz",
}
C3VD_CAMERA = ("cfhq190l_omnidirectional_params.zip", "1gUA7mAM7DSD9oCvPH1hgQ0s2hhg1kOaC")

HAMLYN_SHARE = ("https://unizares-my.sharepoint.com/:f:/g/personal/recasens_unizar_es/"
                "ElBmKehjJ_NKl_PQN1UrDkwB6EJHBBymx8cAISYkOb4DAg?e=7UUTz6")
HAMLYN_SITE = "https://unizares-my.sharepoint.com/personal/recasens_unizar_es"
HAMLYN_FOLDER = ("/personal/recasens_unizar_es/Documents/Doctorado/Endo-Depth-and-Motion/"
                 "Open access files/hamlyn_data")


# ----------------------------------------------------------------------------- Google Drive

def drive_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


QUOTA_HELP = ("Google Drive refused {name}: 'Quota exceeded' (too many downloads of this file "
              "recently). Wait a few hours and re-run the same command (finished files are skipped, "
              "partial ones resume), or download it in a browser signed in to Google ({url}) and put "
              "it in {dest}, or use an authenticated read-only rclone remote: "
              "`rclone authorize \"drive\" --drive-scope drive.readonly` on a machine with a browser, "
              "`rclone config create gdrive drive scope drive.readonly token '<json>'`, then re-run with "
              "`--rclone-remote gdrive` (README, 'Google Drive quota'); delete the token afterwards.")


def _test_zip(path: Path, name: str) -> None:
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
    except zipfile.BadZipFile:
        bad = "(not a zip)"
    if bad:
        path.unlink()
        raise RuntimeError(f"{name}: corrupt ({bad}); deleted, re-run")


def rclone_download(remote: str, file_id: str, out: Path) -> Path:
    """``rclone backend copyid <remote>: <id> <dir>/ --drive-acknowledge-abuse`` into a scratch
    folder (rclone keeps the Drive file name), then moved to ``out``."""
    if shutil.which("rclone") is None:
        raise RuntimeError("rclone not found on PATH (https://rclone.org/install/)")
    tmp = out.parent / f".rclone_{file_id}"
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = ["rclone", "backend", "copyid", f"{remote.rstrip(':')}:", file_id, f"{tmp}/",
           "--drive-acknowledge-abuse"]
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError(f"{out.name}: `{' '.join(cmd)}` failed")
    got = [f for f in tmp.iterdir() if f.is_file()]
    if len(got) != 1:
        raise RuntimeError(f"{out.name}: expected one file in {tmp}, found {len(got)}")
    if out.suffix == ".zip":
        _test_zip(got[0], out.name)
    got[0].replace(out)
    tmp.rmdir()
    print(f"  [ok] {out.name} (rclone)", flush=True)
    return out


def drive_download(file_id: str, out: Path, tries: int = 5, rclone_remote: str | None = None) -> Path:
    """Plain resumable GET (Range from the size of ``.part``); zips are tested before the rename.
    With ``rclone_remote`` the file is fetched through that authenticated rclone remote instead."""
    if out.exists():
        print(f"  [skip] {out.name}")
        return out
    if rclone_remote:
        return rclone_download(rclone_remote, file_id, out)
    url, part = drive_url(file_id), out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with s.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=120) as r:
                if "text/html" in r.headers.get("Content-Type", ""):
                    if "Quota exceeded" in r.text or "Too many users" in r.text:
                        raise RuntimeError(QUOTA_HELP.format(name=out.name, dest=out.parent,
                                                             url=f"https://drive.google.com/file/d/{file_id}/view"))
                    raise requests.RequestException(f"HTML answer (HTTP {r.status_code})")
                if r.status_code not in (200, 206):
                    raise requests.RequestException(f"HTTP {r.status_code}")
                with open(part, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except requests.RequestException as e:
            print(f"  [{out.name}] {e}, retry {attempt + 1}/{tries}", flush=True)
            time.sleep(30)
    else:
        raise RuntimeError(f"{out.name}: download failed, re-run to resume")
    if out.suffix == ".zip":
        _test_zip(part, out.name)
    part.replace(out)
    print(f"  [ok] {out.name}", flush=True)
    return out


# ----------------------------------------------------------------------------- Hamlyn

def hamlyn_download(relpath: str, out: Path) -> Path:
    """SharePoint anonymous share: open the share link (sets the FedAuth cookie), then
    _layouts/15/download.aspx. A fresh cookie is taken for every file."""
    if out.exists():
        print(f"  [skip] {relpath}")
        return out
    s = requests.Session()
    s.headers["User-Agent"] = UA
    for attempt in range(5):
        try:
            s.get(HAMLYN_SHARE, timeout=60)
            src = urllib.parse.quote(f"{HAMLYN_FOLDER}/{relpath}")
            with s.get(f"{HAMLYN_SITE}/_layouts/15/download.aspx?SourceUrl={src}", stream=True, timeout=300) as r:
                if r.status_code != 200 or "text/html" in r.headers.get("Content-Type", ""):
                    raise RuntimeError(f"HTTP {r.status_code} {r.headers.get('Content-Type')}")
                out.parent.mkdir(parents=True, exist_ok=True)
                part = out.with_name(out.name + ".part")
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if out.suffix == ".zip":
                zipfile.ZipFile(part).close()
            part.replace(out)
            print(f"  [ok] {relpath}", flush=True)
            return out
        except (requests.RequestException, RuntimeError, zipfile.BadZipFile) as e:
            print(f"  [{relpath}] {e}, retry {attempt + 1}/5", flush=True)
            time.sleep(30)
    raise RuntimeError(f"Hamlyn {relpath} failed. Manual fallback: open {HAMLYN_SHARE}, download the "
                       f"train and val rectifiedNN.zip files and calibration/NN folders into {out.parent}.")


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("collection", choices=["scared", "hamlyn", "c3vd", "all"])
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--prepared", type=Path, default=Path("data/prepared"),
                   help="sequences already prepared there are not downloaded again")
    p.add_argument("--rclone-remote", metavar="REMOTE",
                   help="fetch Google Drive files (SCARED, C3VD) through this authenticated rclone remote "
                        "(e.g. gdrive) with `rclone backend copyid`; fallback for 'Quota exceeded'")
    a = p.parse_args(argv)

    def drive(file_id, out):
        return drive_download(file_id, out, rclone_remote=a.rclone_remote)

    todo = ["scared", "hamlyn", "c3vd"] if a.collection == "all" else [a.collection]
    failed = []

    def run(fn, *args):
        try:
            fn(*args)
        except RuntimeError as e:
            print(f"  [FAILED] {e}", flush=True)
            failed.append(str(args[-1]))

    if "scared" in todo:
        print("SCARED")
        if not (a.prepared / "scared" / ".done").exists():
            for name, fid in SCARED_DRIVE.items():
                run(drive, fid, a.root / "scared" / name)
    if "hamlyn" in todo:
        print("Hamlyn (17 train + 4 val sequences)")
        for seq in splits.hamlyn_train_sequences() + list(splits.HAMLYN_VAL):
            num = seq[-2:]
            for fn in ("intrinsics.txt", "extrinsics.txt"):
                run(hamlyn_download, f"calibration/{num}/{fn}", a.root / "hamlyn" / "calibration" / num / fn)
            done = a.prepared / "hamlyn" / ("val" if seq in splits.HAMLYN_VAL else "") / seq / ".done"
            if not done.exists():
                run(hamlyn_download, f"{seq}.zip", a.root / "hamlyn" / f"{seq}.zip")
    if "c3vd" in todo:
        print("C3VD (15 train + 3 val sequences)")
        run(drive, C3VD_CAMERA[1], a.root / "c3vd" / "calibration" / C3VD_CAMERA[0])
        for seq in splits.c3vd_train_sequences() + list(splits.C3VD_VAL):
            done = a.prepared / "c3vd" / ("val" if seq in splits.C3VD_VAL else "") / seq / ".done"
            if not done.exists():
                run(drive, C3VD_DRIVE[seq], a.root / "c3vd" / f"{seq}.zip")
    if failed:
        print(f"\nFAILED ({len(failed)}): {failed}\nRe-run the same command to resume.")
        return 1
    print("\nAll requested downloads finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
