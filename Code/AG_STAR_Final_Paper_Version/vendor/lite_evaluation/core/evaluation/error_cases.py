"""Compare CLEAR identity-switch events with the same scorer's correspondences."""
from collections import Counter, defaultdict
import csv
import gzip
import json

import numpy as np

from cache_features import BASE, ROOT, datasets, json_save
from datasets.windows import read_rows
from evaluation.metrics import mask_ambiguous_gt, mot_input
from vendor.trackeval_core.metrics.clear import CLEAR


def switches(report):
    return {(scene, camera, event["frame"], event["gt_id"]): event
            for scene, cameras in report["identity_switches"].items()
            for camera, events in cameras.items() for event in events}


def capture(data_sets, path, targets):
    by_camera = defaultdict(lambda: defaultdict(set))
    for scene, camera, frame, person in targets:
        by_camera[scene, camera][frame].add(person)
    observed = {}
    for data in data_sets:
        scene = data.scene
        pred = {camera: read_rows(path / f"{scene}_{camera}.txt") for camera in data.paths}
        gt, pred, _ = mask_ambiguous_gt(data.frames, data.gt, pred)
        for camera in data.paths:
            frames = by_camera.get((scene, camera))
            if not frames:
                continue
            inputs = mot_input(data.frames, gt[camera], pred[camera])
            gids = sorted({int(row[0]) for f in data.frames for row in gt[camera].get(f, ())})
            pids = sorted({int(row[0]) for f in data.frames for row in pred[camera].get(f, ())})
            last = {}

            def trace(index, true, tracker, _):
                frame = data.frames[index]
                for gid, pid in zip(true, tracker):
                    person, track = gids[gid], pids[pid]
                    if person in frames.get(frame, ()):
                        observed[scene, camera, frame, person] = (track, last.get(person))
                    last[person] = track

            evaluator = CLEAR({"PRINT_CONFIG": False})
            evaluator.camera_traces = [trace]
            evaluator.eval_sequence(inputs)
    return observed


def crossing(annotations, frame, person):
    """Heuristic image-plane crossing. Return the other GT identity if observed."""
    neighbors = (frame - 4, frame, frame + 4)
    boxes = [{row[0]: np.array(row[1:5]) for row in annotations.get(f, ())} for f in neighbors]
    common = boxes[0].keys() & boxes[1].keys() & boxes[2].keys()
    if person not in common:
        return None
    for other in sorted(common - {person}):
        relative = []
        for by_id in boxes:
            a, b = by_id[person], by_id[other]
            center_delta = a[:2] + a[2:] / 2 - b[:2] - b[2:] / 2
            relative.append((center_delta, (a[2:] + b[2:]) / 2))
        if (relative[0][0][0] * relative[2][0][0] < 0 and
                np.all(np.abs(relative[1][0]) <= 0.5 * relative[1][1])):
            return other
    return None


def motion_evidence(method, scene, cases):
    path = ROOT / "predictions/test" / method / f"{scene}_motion.jsonl.gz"
    if not path.exists():
        return
    requests = defaultdict(list)
    for row in cases:
        requests[row["camera"], row["frame"]].append(row)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            for row in requests.get((event["camera"], event["frame"]), ()):
                track = row["after_track"]
                if event["kind"] == "weights" and event["track"] == track:
                    values = event["weights"]
                    residual = event["innovation"]
                    row["history_weights"] = "|".join(f"{value:.6f}" for value in values)
                    row["largest_history_innovation"] = max(residual)
                    index = int(np.argmax(residual))
                    row["largest_innovation_weight"] = values[index]
                    row["history_size"] = len(values)
                if event["kind"] == "conflict" and track in event["tracks"]:
                    row["conflict_track_edges"] = event["tracks"].count(track)
                    row["conflict_cross_vote"] = "|".join(
                        str(vote) for candidate, vote in zip(event["tracks"], event["cross_support"])
                        if candidate == track)


def analyze(manifest, reports, comparisons):
    data_sets = list(datasets(manifest, "test"))
    scene_data = {d.scene: d for d in data_sets}
    cases, summaries = [], []
    all_events = {method: switches(report) for method, report in reports.items()}
    for left, right in comparisons:
        a, b = all_events[left], all_events[right]
        eliminated, introduced = a.keys() - b.keys(), b.keys() - a.keys()
        right_matches = capture(data_sets, ROOT / "predictions/test" / right, eliminated | introduced)
        left_path = BASE / "test_gt" if left == "B0" else ROOT / "predictions/test" / left
        left_matches = capture(data_sets, left_path, eliminated | introduced)
        current = []
        for direction, keys, source in (("removed_switch", eliminated, a), ("added_switch", introduced, b)):
            for key in sorted(keys):
                scene, camera, frame, person = key
                event = source[key]
                baseline_track, baseline_previous = left_matches.get(key, (None, None))
                after_track, after_previous = right_matches.get(key, (None, None))
                other = crossing(scene_data[scene].gt[camera], frame, person)
                counterpart = (after_track, after_previous) if direction == "removed_switch" else (baseline_track, baseline_previous)
                outcome = "unmatched" if counterpart[0] is None else (
                    "no_prior_match" if counterpart[1] is None else "identity_continued")
                current.append(dict(before=left, after=right, scene=scene, camera=camera, frame=frame, gt_id=person,
                                    change=direction, counterpart=outcome, before_track=baseline_track,
                                    before_previous=baseline_previous, after_track=after_track, after_previous=after_previous,
                                    gap=event["gap"], gt_visible_in_gap=event["visible_in_gap"],
                                    crossing_gt_id=other, history_weights=None, largest_history_innovation=None,
                                    largest_innovation_weight=None, history_size=None,
                                    conflict_track_edges=None, conflict_cross_vote=None))
        per_scene = defaultdict(list)
        for row in current:
            per_scene[row["scene"]].append(row)
        for scene, rows in per_scene.items():
            motion_evidence(right, scene, rows)
        counts = Counter()
        for row in current:
            key = row["change"]
            counts[key] += 1
            counts[key + "_" + row["counterpart"]] += 1
            if row["gap"]:
                counts[key + "_after_gap"] += 1
                if row["gt_visible_in_gap"] == 0:
                    counts[key + "_after_gt_absence"] += 1
            if row["crossing_gt_id"] is not None:
                counts[key + "_crossing"] += 1
            if row["conflict_track_edges"]:
                counts[key + "_conflict"] += 1
            if (row["history_size"] and row["largest_history_innovation"] >= 0.20 and
                    row["largest_innovation_weight"] < 1 / row["history_size"]):
                counts[key + "_low_weight_large_innovation"] += 1
        summaries.append(dict(before=left, after=right, same_event=len(a.keys() & b.keys()), **counts))
        cases.extend(current)
    if cases:
        with (ROOT / "analysis/switch_cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=cases[0])
            writer.writeheader()
            writer.writerows(cases)
    json_save(ROOT / "analysis/switch_summary.json", summaries)
    return summaries, cases

