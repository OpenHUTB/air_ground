"""Measure the inference stages corresponding to FUSION Table VI."""
from collections import Counter
from time import perf_counter

import torch

from ag_star.evaluation.scoring import ScoreHook, frame_features
from ag_star.runtime import tracker_api


TIMEPOINTS = 500
COLUMNS = ("Params (M)", "FLOPs (G)", "Memory (MB)", "Feature Extract (s)",
           "Cross-view Assoc. (s)", "Tracker (s)", "Total (s)")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def setup(model, sequence, stan, head, device):
    tracker = tracker_api.MultiCameraTracker(sequence.paths, stan, model.width, device)
    hook = ScoreHook(tracker, stan, head, None, None)
    hook.labels = {}
    tracker.updater.model = hook
    return tracker, hook


def extract(model, groups, head, norms, device):
    groups = [group for group in groups if len(group[1])]
    boxes = {camera: xywh for camera, xywh, _ in groups}
    inputs, features = frame_features(model, groups, norms, device, trees=head is not None and head.adaptive)
    return boxes, inputs, features


def prepare(hook, head, inputs):
    hook.prepared = {camera: head.prepare(crop) for camera, crop in inputs.items()} if head is not None else {}


def measure_flops(model, data, stan, head, norms, device):
    # Explicit attention exposes the same matrix multiplications to the FLOP counter
    # when timm would otherwise use a fused operation.
    fused = [module for module in model.backbone.modules() if getattr(module, "fused_attn", False)]
    try:
        for module in fused:
            module.fused_attn = False
        for sequence, length in data:
            for index in range(length):
                frame, groups = sequence[index]
                crops = sum(len(group[1]) for group in groups)
                if not crops:
                    continue
                tracker, hook = setup(model, sequence, stan, head, device)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
                    boxes, inputs, features = extract(model, groups, head, norms, device)
                    prepare(hook, head, inputs)
                    tracker.step(frame, boxes, features)
                    sync(device)
                flops = sum(event.flops or 0 for event in profile.key_averages())
                if not flops:
                    raise RuntimeError("PyTorch returned no FLOP counts for the sampled inference frame")
                return flops / (crops * 1e9), {"scene": sequence.scene, "frame": frame, "crops": crops}
    finally:
        for module in fused:
            module.fused_attn = True
    raise ValueError("FLOP profiling requires a test frame with person crops")


@torch.inference_mode()
def profile_efficiency(model, sequences, stan, head, norms, device):
    data = []
    remaining = TIMEPOINTS
    for sequence in sequences:
        length = min(remaining, len(sequence))
        if length:
            data.append((sequence, length))
            remaining -= length
        if not remaining:
            break
    flops, sample = measure_flops(model, data, stan, head, norms, device)
    pieces, counts = Counter(), Counter()
    segments = []
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for sequence, length in data:
        tracker, hook = setup(model, sequence, stan, head, device)
        segments.append({"scene": sequence.scene, "first_frame": sequence.frames[0],
                         "last_frame": sequence.frames[length - 1], "cameras": list(sequence.paths)})
        frame_matching = tracker.updater.frame_matching

        def timed_matching(frame):
            sync(device)
            start = perf_counter()
            frame_matching(frame)
            sync(device)
            pieces["matching"] += perf_counter() - start

        tracker.updater.frame_matching = timed_matching
        for index in range(length):
            frame, groups = sequence[index]
            start = perf_counter()
            boxes, inputs, features = extract(model, groups, head, norms, device)
            sync(device)
            features_ready = perf_counter()
            prepare(hook, head, inputs)
            sync(device)
            regions_ready = perf_counter()
            before = pieces["matching"]
            tracker.step(frame, boxes, features)
            sync(device)
            tracked = perf_counter()
            pieces["features"] += features_ready - start
            pieces["regions"] += regions_ready - features_ready
            pieces["tracker"] += max(0., tracked - regions_ready - (pieces["matching"] - before))
            counts.update(timepoints=1, crops=len(features))
    appearance_params = model.backbone.inference_parameter_count()
    params = appearance_params + sum(p.numel() for p in stan.parameters())
    if head is not None:
        params += sum(p.numel() for p in head.parameters())
    association = pieces["matching"] + pieces["regions"]
    memory = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None
    return {
        "table6": dict(zip(COLUMNS, (params / 1e6, flops, memory, pieces["features"], association,
                                     pieces["tracker"], pieces["features"] + association + pieces["tracker"]))),
        "timepoints": counts["timepoints"], "total_crops": counts["crops"], "segments": segments,
        "flops_sample": sample, "flops_scope": "supported PyTorch inference ops per person crop; 1 MAC = 2 FLOPs",
        "time_scope": "feature inference and regions, affinity and assignment, and DeepSORT step",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    }
