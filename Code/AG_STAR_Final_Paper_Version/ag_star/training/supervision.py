"""Build or reuse the paired-frame and tracklet supervision caches."""

from pathlib import Path

from ag_star.runtime import read
from ag_star.training.cache import build_training_cache
from ag_star.training.tracklet import build_tracklet_cache


def cached_supervision(source):
    index = source / "cache/double_frame/index.json"
    marker = source / "cache/supervision/summary.json"
    if not (index.is_file() and marker.is_file()):
        return None
    names = read(index)["eligible"]
    if not names or len(names) != len(set(names)) or any(Path(name).name != name for name in names):
        raise ValueError(f"Invalid training window list: {index}")
    paths = [index.parent / name for name in names]
    labels = {path: marker.parent / path.name for path in paths}
    stats = read(marker)
    if stats["examined_windows"] != len(paths):
        raise ValueError(f"Inconsistent original pseudo-label summary: {marker}")
    if any(not path.is_file() or path.stat().st_size == 0 for path in (*paths, *labels.values())):
        return None
    return paths, labels, stats


def training_inputs(source, output, model, fitting, norms, device):
    for root in (source, output):
        cached = cached_supervision(root)
        if cached is not None:
            print(f"Reusing training caches: {root / 'cache'}", flush=True)
            return cached
    directory = output / "cache/double_frame"
    if not (directory / "index.json").exists():
        # Legacy builder can leave empty placeholders with a .pt suffix
        # when interrupted before writing its index.
        for path in directory.glob("*.pt"):
            if path.stat().st_size == 0:
                path.replace(path.with_suffix(".empty"))
    paths = build_training_cache(model, fitting, norms, device, directory, trees=False)
    labels, stats = build_tracklet_cache(
        model, fitting, norms, device, paths, output / "cache/supervision", version="CVSR")
    return paths, labels, stats
