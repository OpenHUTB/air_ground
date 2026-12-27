"""Resolve repository-local inputs without machine-specific paths."""

import json
import os
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
CONFIGS = ROOT / "configs"
VENDOR = ROOT / "vendor"

BASELINE_RUN = "01_AG_STAR_Baseline_FC"
STAGED_RUN = "02_CVSR_Staged_Training"
CVSR_RUN = "03_CVSR_Recomputed_Evaluation"
PAPER_RUN = "04_TCAV_Final_Evaluation"


def dataset_root(project, name):
    """Resolve a dataset below the repository Data directory."""
    path = Path(project).resolve() / "Data" / name
    if name == "AGPedTrack-Sim" and not (path / "1").is_dir() and (path / name / "1").is_dir():
        return path / name
    return path


def weights_root(project):
    """Resolve the repository Weights directory or an explicit override."""
    override = os.environ.get("AIR_GROUD_WEIGHTS_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(project).resolve() / "Weights"


def relative_path(path, directory):
    """Record a portable path in experiment settings."""
    return Path(os.path.relpath(path, directory)).as_posix()


def runs_root(project):
    return Path(project).resolve() / "Experiment_Results" / "Runs"


def paper_files(project, group):
    """Resolve the paper inputs from the repository-relative manifest."""
    root = weights_root(project)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing paper weight manifest: {manifest}")
    catalog = json.loads(manifest.read_text(encoding="utf-8"))
    entry = catalog["datasets"][group]
    files = {key: root / entry[key] for key in ("backbone", "fc", "metadata")}
    if entry.get("cvsr"):
        files["cvsr"] = root / entry["cvsr"]
    return files


# Legacy helpers still used by the bundled Baseline/CVMHT code.
def baseline_cvmht_outputs(platform):
    return weights_root(PROJECT_ROOT) / "Legacy" / "Lite" / "CVMHT_AAAI20" / platform / "outputs"


def published_artifact(outputs, pointer, key, legacy_outputs):
    """Resolve new relative index paths and archived machine-specific paths."""
    for folder in (outputs, legacy_outputs):
        index = folder / pointer
        if not index.is_file():
            continue
        value = json.loads(index.read_text(encoding="utf-8-sig"))[key]
        saved = PurePosixPath(value.replace("\\", "/"))
        parts = saved.parts
        if ".." in parts or not parts:
            raise ValueError(f"Invalid artifact path in {index}")
        if saved.is_absolute() or ":" in parts[0]:
            if "outputs" not in parts:
                raise ValueError(f"Expected an artifact inside outputs in {index}")
            relative = parts[len(parts) - parts[::-1].index("outputs"):]
        else:
            relative = parts[1:] if parts[0] == "outputs" else parts
        artifact = folder.joinpath(*relative).resolve()
        if folder.resolve() not in artifact.parents:
            raise ValueError(f"Artifact escapes the checkpoint folder in {index}")
        if artifact.is_file():
            return artifact
    raise FileNotFoundError(f"No saved {key} for {pointer} in {outputs}")


def latest_baseline_finetune(legacy_outputs):
    outputs = baseline_cvmht_outputs("Server")
    for pointer in ("latest_lite_finetuning.json", "latest_finetuning.json"):
        try:
            return published_artifact(outputs, pointer, "checkpoint", legacy_outputs)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"No completed Baseline fine-tuning checkpoint in {outputs}. Run finetune first.")
