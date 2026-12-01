"""Download the EndoDepth-X training collections.

    python -m edx.download {scared,hamlyn,c3vd,all} --root data/raw [--cookies cookies.txt]

Only training material is requested where the source allows it:

* SCARED  - ``dataset1.zip`` ... ``dataset9.zip`` from a public Google Drive mirror. Each zip
            holds whole datasets, including pre-evaluation and test keyframes, so
            ``python -m edx.prepare`` extracts them, deletes the pre-evaluation/test keyframes
            and then deletes the zips.
* Hamlyn  - the 17 train ``rectifiedNN.zip`` files and their ``calibration/NN`` folders from the
            public Endo-Depth-and-Motion SharePoint share. Pre-evaluation and test sequences are
            never requested.
* C3VD    - the 15 train sequences (Google Drive, one zip per sequence) and the camera model
            (kept for reference; the pinhole K derived from it is in edx/datasets.py).

Downloads are resumable (HTTP range requests) and retried. Google Drive often refuses
anonymous downloads of large files ("Too many users have viewed or downloaded this file");
export your browser cookies for drive.google.com in Netscape format and pass ``--cookies``.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import re
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

import requests

from . import splits

CHUNK = 1 << 20

# Google Drive file ids of the SCARED mirror (folder 13BsILXvoUpRarP63ViQuC7q3MYhHFOsH) with sizes.
SCARED_DRIVE = {
    "dataset1.zip": ("1NfnoaombQ6aQC9AFVlOLkCjNigbGFJEX", 41611975),
    "dataset2.zip": ("1YSTROzEHC7sXuwLknmCgT8PDnj2tUToM", 173771471),
    "dataset3.zip": ("1LN-cd1jw3xivMyBxaTcf18fmhj9tU_DR", 131413479),
    "dataset4.zip": ("1njcWISXlvYoB4e7HaDUgg3ASebOciVjP", 68122336),
    "dataset5.zip": ("1qtSYudBv080iNxK52S5zNcS9_gJ4VOdn", 131211572),
    "dataset6.zip": ("1mHKQWaaOZEH85vF9wDWH981v7ZCsk2wn", 140605614),
    "dataset7.zip": ("1R5ynCctVtjqKqUVPwMD3XwkK6AJ6aK9D", 132902415),
    "dataset8.zip": ("1Yl8SLS_IfuK1SG1Sp-HB8HCMM91CxjqT", 120096230),
    "dataset9.zip": ("1LuJH96vUOBc4hQXG2wJLrA3-gAVK7nhD", 143249826),
}

# C3VD v1 (durrlab.github.io/C3VD): one Google Drive file per registered sequence.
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
C3VD_CAMERA_ZIP = ("cfhq190l_omnidirectional_params.zip", "1gUA7mAM7DSD9oCvPH1hgQ0s2hhg1kOaC")

HAMLYN_SHARE = ("https://unizares-my.sharepoint.com/:f:/g/personal/recasens_unizar_es/"
                "ElBmKehjJ_NKl_PQN1UrDkwB6EJHBBymx8cAISYkOb4DAg?e=7UUTz6")

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) endodepthx-baseline"


class DownloadError(RuntimeError):
    pass


class QuotaError(DownloadError):
    """Google Drive refused the file; retrying within minutes does not help."""


def make_session(cookies: str | None = None) -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    if cookies:
        jar = http.cookiejar.MozillaCookieJar(cookies)
        jar.load(ignore_discard=True, ignore_expires=True)
        for c in jar:
            s.cookies.set_cookie(c)
    return s


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def fetch(session: requests.Session, url: str, out: Path, expected_size: int | None = None,
          retries: int = 8, html_hint: str = "") -> Path:
    """Resumable download of ``url`` to ``out`` (``out.part`` while in progress)."""
    if out.exists() and (expected_size is None or out.stat().st_size == expected_size):
        print(f"  [skip] {out.name} already present")
        return out
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as r:
                ctype = r.headers.get("Content-Type", "")
                if r.status_code == 416 and have:  # already complete
                    break
                if r.status_code not in (200, 206) or "text/html" in ctype:
                    body = r.text[:2000] if "text/html" in ctype else ""
                    quota = "Too many users" in body or "quota" in body.lower()
                    err = QuotaError if quota else DownloadError
                    raise err(f"HTTP {r.status_code} ({ctype})"
                              f"{' - Google Drive quota exceeded' if quota else ''}{html_hint}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else expected_size
                t0, done = time.time(), have
                with open(part, mode) as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - t0 > 10:
                            pct = f" {100 * done / total:.0f}%" if total else ""
                            print(f"    {out.name}: {_human(done)}{pct}", flush=True)
                            t0 = time.time()
            size = part.stat().st_size
            if expected_size and size != expected_size:
                raise DownloadError(f"size {size} != expected {expected_size}")
            if total and size < total:
                raise DownloadError(f"incomplete: {size}/{total}")
            break
        except (requests.RequestException, DownloadError) as e:
            if attempt == retries or isinstance(e, QuotaError):
                raise DownloadError(f"giving up on {out.name}: {e}") from e
            wait = min(300, 10 * 2 ** (attempt - 1))
            print(f"  [retry {attempt}/{retries}] {out.name}: {e}; waiting {wait}s", flush=True)
            time.sleep(wait)
    if out.suffix == ".zip":
        try:
            with zipfile.ZipFile(part) as z:
                z.namelist()
        except zipfile.BadZipFile as e:
            part.unlink()
            raise DownloadError(f"{out.name} is not a valid zip; deleted, run again") from e
    part.replace(out)
    print(f"  [ok] {out.name} ({_human(out.stat().st_size)})")
    return out


def drive_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


DRIVE_HINT = ("\n    Google Drive refused the download. Open drive.google.com in a browser logged into a "
              "Google account, export its cookies (Netscape cookies.txt) and rerun with --cookies "
              "cookies.txt. Downloads resume where they stopped.")


def download_scared(root: Path, session: requests.Session, retries: int, prepared: Path) -> None:
    out = root / "scared"
    print(f"SCARED -> {out}")
    if (prepared / "scared" / ".done").exists():
        print("  [skip] SCARED already prepared")
        return
    for name, (fid, size) in SCARED_DRIVE.items():
        fetch(session, drive_url(fid), out / name, size, retries, DRIVE_HINT)
    print("  note: these zips also contain pre-evaluation/test keyframes; "
          "`python -m edx.prepare` extracts them, deletes the forbidden keyframes and the zips.")


def download_c3vd(root: Path, session: requests.Session, retries: int, prepared: Path,
                  only: list[str] | None = None) -> None:
    out = root / "c3vd"
    print(f"C3VD -> {out} (15 train sequences only)")
    train = splits.c3vd_train_sequences()
    assert set(train) == set(C3VD_DRIVE), "C3VD id table and split disagree"
    fetch(session, drive_url(C3VD_CAMERA_ZIP[1]), out / "calibration" / C3VD_CAMERA_ZIP[0],
          None, retries, DRIVE_HINT)
    failed = []
    for seq in train:
        if only and seq not in only:
            continue
        if (prepared / "c3vd" / seq / ".done").exists():
            print(f"  [skip] {seq} already prepared")
            continue
        try:
            fetch(session, drive_url(C3VD_DRIVE[seq]), out / f"{seq}.zip", None, retries, DRIVE_HINT)
        except DownloadError as e:
            print(f"  [fail] {seq}: {e}")
            failed.append(seq)
    if failed:
        raise DownloadError(f"C3VD sequences not downloaded: {failed}. Rerun (optionally with "
                            "--cookies); finished files are skipped.")


# ----------------------------------------------------------------------------- Hamlyn

HAMLYN_MANUAL = """
Automatic Hamlyn download failed. Manual steps:
  1. Open {share}
  2. Download ONLY these train files: {zips}
     and the folders calibration/{{{calib}}} (or the whole 'calibration' folder).
     Do NOT download rectified23-27 (pre-evaluation/test).
  3. Put them in {dest} so that you have
       {dest}/rectified01.zip ... and {dest}/calibration/01/intrinsics.txt ...
     (A whole-folder 'hamlyn_data.zip' from the SharePoint "Download" button is accepted too;
      `python -m edx.prepare` keeps only the train sequences and deletes the archive.)
  4. Run `python -m edx.prepare` as usual.
"""


def _hamlyn_rest(session: requests.Session):
    """Open the anonymous share and return (site url, server-relative folder path)."""
    r = session.get(HAMLYN_SHARE, allow_redirects=True, timeout=60)
    r.raise_for_status()
    q = urllib.parse.urlparse(r.url)
    folder = urllib.parse.parse_qs(q.query).get("id", [None])[0]
    m = re.match(r"(/personal/[^/]+)/", q.path)
    if not folder or not m or "FedAuth" not in session.cookies.get_dict():
        raise DownloadError(f"unexpected SharePoint redirect: {r.url}")
    site = f"{q.scheme}://{q.netloc}{m.group(1)}"
    return site, folder


def _sp_json(session, url, retries=5):
    for attempt in range(retries):
        r = session.get(url, headers={"Accept": "application/json;odata=nometadata"}, timeout=60)
        if r.ok and r.headers.get("Content-Type", "").startswith("application/json"):
            return r.json()["value"]
        time.sleep(5 * (attempt + 1))
    raise DownloadError(f"SharePoint listing failed: {url} -> HTTP {r.status_code}")


def _sp_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/-_.")


def download_hamlyn(root: Path, session: requests.Session, retries: int, prepared: Path) -> None:
    out = root / "hamlyn"
    train = splits.hamlyn_train_sequences()
    print(f"Hamlyn -> {out} (17 train sequences only)")
    try:
        site, folder = _hamlyn_rest(session)
        api = f"{site}/_api/web/GetFolderByServerRelativeUrl('{_sp_path(folder)}')"
        files = {f["Name"]: int(f["Length"]) for f in _sp_json(session, f"{api}/Files?$select=Name,Length")}
        for seq in train:
            name = f"{seq}.zip"
            if name not in files:
                raise DownloadError(f"{name} not in the shared folder")
            num = seq[-2:]
            for fn in ("intrinsics.txt", "extrinsics.txt"):
                url = (f"{site}/_api/web/GetFileByServerRelativeUrl("
                       f"'{_sp_path(f'{folder}/calibration/{num}/{fn}')}')/$value")
                fetch(session, url, out / "calibration" / num / fn, None, retries)
            if (prepared / "hamlyn" / seq / ".done").exists():
                print(f"  [skip] {seq} already prepared")
                continue
            url = f"{site}/_api/web/GetFileByServerRelativeUrl('{_sp_path(f'{folder}/{name}')}')/$value"
            fetch(session, url, out / name, files[name], retries)
    except (requests.RequestException, DownloadError, KeyError, ValueError) as e:
        print(f"  [fail] {e}")
        print(HAMLYN_MANUAL.format(share=HAMLYN_SHARE, dest=out,
                                   zips=", ".join(f"{s}.zip" for s in train),
                                   calib=",".join(s[-2:] for s in train)))
        raise DownloadError("Hamlyn download failed") from e


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("collection", choices=["scared", "hamlyn", "c3vd", "all"])
    p.add_argument("--root", default="data/raw", type=Path, help="download directory")
    p.add_argument("--prepared", default="data/prepared", type=Path,
                   help="prepared data directory (sequences already prepared are not downloaded again)")
    p.add_argument("--cookies", default=None, help="Netscape cookies.txt (Google Drive quota)")
    p.add_argument("--retries", type=int, default=8)
    p.add_argument("--c3vd_sequences", nargs="*", default=None,
                   help="download only these C3VD train sequences")
    args = p.parse_args(argv)

    session = make_session(args.cookies)
    todo = ["scared", "hamlyn", "c3vd"] if args.collection == "all" else [args.collection]
    errors = {}
    for c in todo:
        try:
            if c == "scared":
                download_scared(args.root, session, args.retries, args.prepared)
            elif c == "hamlyn":
                download_hamlyn(args.root, make_session(), args.retries, args.prepared)
            else:
                download_c3vd(args.root, session, args.retries, args.prepared, args.c3vd_sequences)
        except DownloadError as e:
            errors[c] = str(e)
    if errors:
        print("\nFAILED: " + json.dumps(errors, indent=2))
        return 1
    print("\nAll requested downloads finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
