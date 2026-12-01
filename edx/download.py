"""Download the EndoDepth-X training collections.

    python -m edx.download {scared,hamlyn,c3vd,all} --root data/raw

* SCARED  - ``dataset1.zip`` ... ``dataset9.zip`` from a public Google Drive mirror
            (folder 13BsILXvoUpRarP63ViQuC7q3MYhHFOsH). They hold whole datasets, including
            pre-evaluation and test keyframes; ``python -m edx.prepare`` extracts them, deletes
            the pre-evaluation/test keyframes and then deletes the zips.
* Hamlyn  - only the 17 train ``rectifiedNN.zip`` and their ``calibration/NN`` files from the
            public Endo-Depth-and-Motion SharePoint share.
* C3VD    - only the 15 train sequences (Google Drive, one zip per sequence) and the camera model
            (kept for reference; the pinhole K derived from it is in edx/datasets.py).

Google Drive answers full downloads of popular files with a "Quota exceeded" page, but serves
HTTP range requests. Files are therefore fetched in 64 MB ranges (4 in parallel) into a
``.part`` file; finished ranges are listed in ``.part.done`` so an interrupted download resumes.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from . import splits

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
CHUNK = 64 << 20
THREADS = 4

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
# C3VD v1 (durrlab.github.io/C3VD), train sequences only.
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


def drive_download(file_id: str, out: Path, tries: int = 40, wait: int = 60) -> Path:
    """Chunked range download with resume; validates zips before the final rename."""
    if out.exists():
        print(f"  [skip] {out.name}")
        return out
    url, part, done_file = drive_url(file_id), out.with_name(out.name + ".part"), out.with_name(out.name + ".part.done")
    s = requests.Session()
    s.headers["User-Agent"] = UA
    for attempt in range(tries):  # Drive answers 404 / HTML intermittently when rate limiting
        r = s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        if r.status_code == 206 and "Content-Range" in r.headers:
            size = int(r.headers["Content-Range"].split("/")[-1])
            break
        print(f"  [{out.name}] probe HTTP {r.status_code}, retry {attempt + 1}/{tries} in {wait}s", flush=True)
        time.sleep(wait)
    else:
        raise RuntimeError(f"Google Drive does not serve {out.name} ({file_id})")

    out.parent.mkdir(parents=True, exist_ok=True)
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    done = {int(x) for x in done_file.read_text().split()} if done_file.exists() else set()
    todo = [o for o in range(0, size, CHUNK) if o not in done]
    lock = threading.Lock()

    def get(offset):
        end = min(offset + CHUNK, size) - 1
        for attempt in range(tries):
            try:
                r = s.get(url, headers={"Range": f"bytes={offset}-{end}"}, timeout=300)
                if r.status_code == 206 and len(r.content) == end - offset + 1:
                    with lock:
                        with open(part, "r+b") as f:
                            f.seek(offset)
                            f.write(r.content)
                        with open(done_file, "a") as f:
                            f.write(f"{offset}\n")
                    return
                msg = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                msg = str(e)
            print(f"  [{out.name}] range {offset}: {msg}, retry {attempt + 1}/{tries}", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"{out.name}: range {offset} failed")

    print(f"  {out.name}: {size / 2**20:.0f} MB, {len(todo)} chunks to fetch", flush=True)
    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(get, todo))
    if out.suffix == ".zip":
        with zipfile.ZipFile(part) as z:
            bad = z.testzip()
        if bad:
            part.unlink()
            done_file.unlink()
            raise RuntimeError(f"{out.name}: corrupt member {bad}; deleted, run again")
    part.replace(out)
    done_file.unlink(missing_ok=True)
    print(f"  [ok] {out.name}")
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
                       f"train rectifiedNN.zip files and calibration/NN folders into {out.parent}.")


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("collection", choices=["scared", "hamlyn", "c3vd", "all"])
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--prepared", type=Path, default=Path("data/prepared"),
                   help="sequences already prepared there are not downloaded again")
    a = p.parse_args(argv)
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
                run(drive_download, fid, a.root / "scared" / name)
    if "hamlyn" in todo:
        print("Hamlyn (17 train sequences)")
        for seq in splits.hamlyn_train_sequences():
            num = seq[-2:]
            for fn in ("intrinsics.txt", "extrinsics.txt"):
                run(hamlyn_download, f"calibration/{num}/{fn}", a.root / "hamlyn" / "calibration" / num / fn)
            if not (a.prepared / "hamlyn" / seq / ".done").exists():
                run(hamlyn_download, f"{seq}.zip", a.root / "hamlyn" / f"{seq}.zip")
    if "c3vd" in todo:
        print("C3VD (15 train sequences)")
        run(drive_download, C3VD_CAMERA[1], a.root / "c3vd" / "calibration" / C3VD_CAMERA[0])
        for seq in splits.c3vd_train_sequences():
            if not (a.prepared / "c3vd" / seq / ".done").exists():
                run(drive_download, C3VD_DRIVE[seq], a.root / "c3vd" / f"{seq}.zip")
    if failed:
        print(f"\nFAILED ({len(failed)}): {failed}\nRe-run the same command to resume.")
        return 1
    print("\nAll requested downloads finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
