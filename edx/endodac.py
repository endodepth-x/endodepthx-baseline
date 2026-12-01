"""Import helper for the EndoDAC code base.

EndoDAC (https://github.com/BeileiCui/EndoDAC) is not redistributed with this repository.
``scripts/setup_env.sh`` clones it at a pinned commit into ``third_party/EndoDAC`` and this
module puts that checkout on ``sys.path`` so that its modules can be imported as EndoDAC
itself imports them (``models``, ``utils``, ``options``, ``trainer_end_to_end``).
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

ENDODAC_URL = "https://github.com/BeileiCui/EndoDAC"
ENDODAC_COMMIT = "22ec911b270d056fdd7f430474e4be407cce8287"

REPO_ROOT = Path(__file__).resolve().parent.parent


def endodac_root() -> Path:
    """Location of the EndoDAC checkout (``$EDX_ENDODAC_DIR`` or ``third_party/EndoDAC``)."""
    return Path(os.environ.get("EDX_ENDODAC_DIR", REPO_ROOT / "third_party" / "EndoDAC")).resolve()


def _check_commit(root: Path) -> None:
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return
    if head != ENDODAC_COMMIT:
        warnings.warn(f"EndoDAC checkout at {root} is at {head}, expected {ENDODAC_COMMIT}")


def setup_endodac() -> Path:
    """Make the EndoDAC modules importable. Idempotent."""
    root = endodac_root()
    if not (root / "trainer_end_to_end.py").is_file():
        raise RuntimeError(
            f"EndoDAC not found at {root}. Run scripts/setup_env.sh, or clone it yourself:\n"
            f"  git clone {ENDODAC_URL} {root} && git -C {root} checkout {ENDODAC_COMMIT}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        _check_commit(root)
    # EndoDAC's ``datasets`` folder has no __init__.py and its name clashes with the Hugging Face
    # ``datasets`` package. Bind the name to EndoDAC's folder so ``import datasets`` inside
    # EndoDAC (trainer_end_to_end.py) resolves to it.
    mod = sys.modules.get("datasets")
    ds_dir = str(root / "datasets")
    if mod is None or ds_dir not in list(getattr(mod, "__path__", [])):
        pkg = types.ModuleType("datasets")
        pkg.__path__ = [ds_dir]
        sys.modules["datasets"] = pkg
    return root


def import_endodac():
    """Return a namespace with the EndoDAC modules used by the baseline."""
    setup_endodac()
    import importlib

    ns = types.SimpleNamespace()
    ns.mono_dataset = importlib.import_module("datasets.mono_dataset")
    ns.endodac = importlib.import_module("models.endodac")
    ns.encoders = importlib.import_module("models.encoders")
    ns.decoders = importlib.import_module("models.decoders")
    ns.layers = importlib.import_module("utils.layers")
    ns.utils = importlib.import_module("utils.utils")
    ns.trainer = importlib.import_module("trainer_end_to_end")
    ns.options = importlib.import_module("options")
    return ns
