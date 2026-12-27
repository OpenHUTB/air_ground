"""Portable loading and resumable experiment artifacts."""
from contextlib import contextmanager
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys

import torch

from ag_star.paths import ROOT, VENDOR

TRAINING = VENDOR / "MvMHATpp_Lite/pretraining_CVMHT_AAAI20"
sys.path[:0] = [str(VENDOR)]
from lite_evaluation import run as tracker_api  # initializes original tracker import paths
sys.path.append(str(TRAINING.parent))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return tracker_api.sha(path)


def json_save(path, value):
    tracker_api.save(path, value)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def torch_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def torch_read(path):
    try:
        return torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError:
        # PyTorch 1.13 rejects normal float fields as well as legacy NumPy RNG
        # metadata. All paths here are project-generated or explicitly supplied
        # as trusted initialization checkpoints.
        if torch.__version__.split(".", 1)[0] != "1" and not path.name == "last.pt":
            raise
        return torch.load(path, weights_only=False, map_location="cpu")


def model_state_hash(state):
    fingerprint = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        fingerprint.update(key.encode())
        fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def software_hash():
    # Limit hashing to code. Data and weights are kept separately at the repository root.
    paths = [ROOT / "run.py"]
    for directory in (ROOT / "ag_star", VENDOR):
        paths.extend(sorted(directory.rglob("*.py")))
    return json_hash({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})


def bind_settings(path, value):
    if path.is_file() and read(path) != value:
        raise ValueError(f"Previous run has different settings: {path}")
    json_save(path, value)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {path.parent}") from exc
        yield
