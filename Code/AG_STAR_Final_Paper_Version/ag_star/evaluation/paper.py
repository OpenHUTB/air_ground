"""Evaluate published AG-STAR checkpoints with independent CVSR and TCAV switches."""

import csv
from collections import Counter
from dataclasses import asdict
from time import perf_counter

import torch

from ag_star.evaluation.results import save_comparison
from ag_star.evaluation import scoring, tracking
from ag_star.inputs import frozen_inputs, frozen_model
from ag_star.models.tcav import TCAVConfig
from ag_star.paths import CONFIGS, PAPER_RUN, paper_files, runs_root, weights_root
from ag_star.protocol import GROUPS, METRICS
from ag_star.runtime import bind_settings, json_save, locked, read, sha, software_hash, torch_read
from ag_star.training.head import head_at


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(src, ref):
    done = read(src / "complete.json")
    rows = read_rows(src / "comparison.csv")
    phase = "cvsr"
    tested = [r for r in rows if r["method"] == "CVSR" and r["phase"] == phase]
    scores = {int(r["phase_epoch"]): float(r["AIDF1"]) for r in tested}
    if len(tested) != 3 or set(scores) != {1, 3, 5}:
        raise ValueError("Expected exactly three recomputed CVSR evaluations")
    epoch = max(scores, key=lambda e: (scores[e], -e))
    best = done["best"]
    if not (epoch == ref["epoch"] == done[f"best_{phase}_epoch"] == best["phase_epoch"]
            and best["method"] == "CVSR" and best["phase"] == phase
            and best["AIDF1"] == scores[epoch] and best["test_timepoints"] == ref["timepoints"]):
        raise ValueError("Archived best CVSR differs from the reported CVSR selection")
    baseline, = [r for r in rows if r["method"] == "Baseline"]
    if int(baseline["test_timepoints"]) != ref["timepoints"] or int(baseline["fc_epoch"]) != 10:
        raise ValueError("Unexpected baseline coverage or FC epoch")
    return [baseline, dict(best, method="Baseline+CVSR")], [done["baseline_review"], done["cvsr_review"]]


def history_rows(weights, folder, ref):
    old = weights / "Association_Review_Unlink" / folder
    if not (old / "comparison.csv").is_file():
        return []
    chosen = []
    for row in read_rows(old / "comparison.csv"):
        if not row["method"].endswith("Association-Review-Unlink"):
            continue
        sig = old / row["method"].removeprefix("Baseline+") / "settings.json"
        if not sig.is_file():
            continue
        prev = read(sig)
        cvsr = ref["cvsr_sha256"] if "CVSR+" in row["method"] else None
        if (prev.get("cvsr_sha256") == cvsr and int(row["test_timepoints"]) == ref["timepoints"]
                and all(prev.get(k) == ref[k] for k in ("fc_sha256", "test_partition"))):
            chosen.append(row)
    return chosen


def summarize(dest, test, result, count, tcav):
    if result["frames"] != count or set(result["by_scene"]) != {str(x.scene) for x in test}:
        raise ValueError(f"Incomplete evaluation in {dest}")
    events, telemetry = Counter(), Counter()
    for seq in test:
        if tcav:
            report = read(dest / f"{seq.scene}_tcav.json")
            events.update(e["kind"] for e in report["events"])
            telemetry.update(report["telemetry"])
        for view in seq.paths:
            if not (dest / "predictions" / f"{seq.scene}_{view}.txt").is_file():
                raise FileNotFoundError(f"Missing prediction: {dest} {seq.scene} {view}")
    if not tcav:
        return {}
    counts = {k: events[k] for k in ("override", "unlink", "recovery", "unlink_deferred")}
    counts.update(events)
    json_save(dest / "event_counts.json", counts)
    json_save(dest / "telemetry.json", dict(telemetry))
    return counts


def compare(rows):
    scores = {row["method"]: float(row["AIDF1"]) for row in rows}
    if len(rows) != len(VARIANTS) or set(scores) != set(VARIANTS.values()):
        raise ValueError("Expected one result for each CVSR and TCAV setting")
    cvsr, tcav, together = scores["Baseline+CVSR"], scores["Baseline+TCAV"], scores["CVSR+TCAV"]
    return dict(metric="AIDF1", cvsr=cvsr, tcav=tcav, cvsr_tcav=together,
                delta_vs_cvsr_pp=100 * (together - cvsr),
                delta_vs_tcav_pp=100 * (together - tcav), beats_both=together > max(cvsr, tcav))


def load_cvsr(checkpoint, fc, ref, cfg, device):
    """Verify the exact paper checkpoint, including its original serialized header."""
    if sha(checkpoint) != ref["cvsr_sha256"]:
        raise ValueError("CVSR checkpoint changed")
    state = torch_read(checkpoint)
    expected = dict(epoch=ref["epoch"], initial_stan_sha256=fc,
                    intervention_fc="recompute_candidate_subset")
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError("Invalid CVSR checkpoint metadata")
    return head_at("CVSR", state, cfg["cvsr_seed"], device).eval().requires_grad_(False)


# Order matches the four rows of the paper's ablation table.
VARIANTS = {
    (False, False): "Baseline",
    (False, True): "Baseline+TCAV",
    (True, False): "Baseline+CVSR",
    (True, True): "CVSR+TCAV",
}
COLUMNS = ("method", "CVSR", "TCAV", "fc_epoch", "cvsr_epoch", "test_timepoints", *METRICS)


def variants(args):
    if args.command == "check":
        return [(True, True)]
    if args.ablation:
        return list(VARIANTS)
    if args.cvsr is None:
        # Original command: score two TCAV variants and retain the two archived rows.
        return [(False, True), (True, True)]
    return [(bool(args.cvsr), bool(args.tcav))]


def infer(model, head, test, norms, device, dest, tcav):
    if tcav:
        return tracking.evaluate(model, head, test, norms, device, dest)
    # Reuse the exact non-TCAV tracker used to score the baseline and CVSR during training.
    return scoring.evaluate(model, test, {dest.name: head}, norms, device, dest.parent)[dest.name]


def run_variant(model, head, test, norms, device, dest, signature, count):
    tcav = signature["tcav"]
    marker = dest / "metrics.json"
    if marker.exists() and not (dest / "settings.json").is_file():
        raise ValueError(f"Missing evaluation provenance: {dest}")
    bind_settings(dest / "settings.json", signature)
    cached = marker.is_file() and all(
        (not tcav or (dest / f"{seq.scene}_tcav.json").is_file())
        and all((dest / "predictions" / f"{seq.scene}_{view}.txt").is_file() for view in seq.paths)
        for seq in test
    )
    print(f"{'Reusing' if cached else 'Evaluating'} {dest.name}, {count} synchronized timepoints")
    if cached:
        result = read(marker)
    else:
        start = perf_counter()
        result = infer(model, head, test, norms, device, dest, tcav)
        result["evaluation_seconds"] = perf_counter() - start
    events = summarize(dest, test, result, count, tcav)
    metrics = {key: result["combined"][key] for key in METRICS}
    json_save(marker, result)
    seconds = result["evaluation_seconds"]
    print(f"{dest.name}: AIDF1={metrics['AIDF1']:.2%}, IDF1={metrics['IDF1']:.2%}, "
          f"IDSW={metrics['IDSW']}, evaluation={seconds / 60:.1f} min")
    return metrics, dict(method=dest.name, events=events, cached=cached, evaluation_seconds=seconds)


def run(args):
    group = args.group
    requested = variants(args)
    need_cvsr = any(cvsr for cvsr, _ in requested)
    legacy = args.command == "evaluate" and not args.ablation and args.cvsr is None
    runs = runs_root(args.project_root)
    folder = group + "_" + GROUPS[group]
    out = runs / PAPER_RUN / folder
    if args.command == "evaluate" and not legacy:
        out = out / "Ablation" if args.ablation else out / "Single" / VARIANTS[requested[0]]
    ref = read(CONFIGS / "paper_evaluation.json")[group]
    epoch, count = ref["epoch"], ref["timepoints"]
    files = paper_files(args.project_root, group)
    src = files["metadata"]
    cfg = read(src / "settings.json")
    if (src / cfg["imported_fc"]["path"]).resolve() != files["fc"].resolve():
        raise ValueError("Baseline FC path differs from the weight manifest")
    if cfg["test_partition_sha256"] != ref["test_partition"]:
        raise ValueError("Dataset partition changed")
    if need_cvsr:
        if "cvsr" not in files:
            raise FileNotFoundError(f"No CVSR checkpoint listed in the weight manifest for {group}")
        checkpoint = files["cvsr"]
    if args.check_weights:
        device = torch.device("cpu")
        model, fc = frozen_model(args, group, src, cfg, device)
        if fc != ref["fc_sha256"]:
            raise ValueError("Frozen FC differs from archive")
        if need_cvsr:
            load_cvsr(checkpoint, fc, ref, cfg, device)
        print(f"{group}: verified backbone and FC" + (f", CVSR {checkpoint}" if need_cvsr else ""))
        return
    device = torch.device(cfg["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Use the server GPU environment")
    rows = []
    if legacy:
        rows, history = select(src, ref)
        history += history_rows(runs, folder, ref)
        selected_epoch = rows[1]["cvsr_epoch"]
    with locked(out / ".lock"):
        model, _, test, audit, fc = frozen_inputs(args, group, src, cfg, device)
        if fc != ref["fc_sha256"] or sum(map(len, test)) != count:
            raise ValueError("Frozen FC or full test coverage differs from archive")
        head = load_cvsr(checkpoint, fc, ref, cfg, device) if need_cvsr else None
        norms = model.norms(device)
        json_save(out / "split_audit.json", audit)
        if need_cvsr:
            weight_path = checkpoint.relative_to(weights_root(args.project_root))
            selection = dict(ref, path="Weights/" + weight_path.as_posix())
            if legacy:
                selection["cvsr_result"] = rows[1]
            json_save(out / "selected_cvsr.json", selection)
        code = software_hash()
        log = []
        for cvsr, tcav in requested:
            name = VARIANTS[cvsr, tcav]
            sig = dict(method=name, group=group, cvsr=cvsr, tcav=tcav, test_partition=ref["test_partition"],
                       fc_sha256=fc, cvsr_sha256=ref["cvsr_sha256"] if cvsr else None,
                       model_sha256=cfg["fc_protocol"]["appearance_sha256"],
                       config=asdict(TCAVConfig()) if tcav else None, code=code)
            dest = out / name if legacy or args.ablation else out
            metrics, entry = run_variant(model, head if cvsr else None, test, norms, device,
                                         dest, sig, count)
            log.append(entry)
            row = dict(method=name, fc_epoch=cfg["fc_protocol"]["epochs"], test_timepoints=count, **metrics)
            if legacy:
                row.update(phase="cvsr" if cvsr else "baseline", phase_epoch=epoch if cvsr else 0,
                           cvsr_epoch=selected_epoch if cvsr else 0)
            else:
                row.update(CVSR=int(cvsr), TCAV=int(tcav), cvsr_epoch=epoch if cvsr else 0)
            rows.append(row)
            if legacy:
                rows.sort(key=lambda item: list(VARIANTS.values()).index(item["method"]))
            save_comparison(out, rows, columns=None if legacy else COLUMNS)
        summary = dict(group=group, evaluations=log, best_cvsr_epoch=epoch if need_cvsr else None)
        if legacy or args.ablation:
            comparison = compare(rows)
            json_save(out / "ablation.json", comparison)
            by_method = {row["method"]: row for row in rows}
            summary.update(ablation=comparison, baseline_tcav=by_method["Baseline+TCAV"],
                           cvsr_tcav=by_method["CVSR+TCAV"])
            print("AG-STAR AIDF1 vs CVSR {delta_vs_cvsr_pp:+.3f} pp, vs TCAV {delta_vs_tcav_pp:+.3f} pp"
                  .format(**comparison))
        if legacy:
            tmp = out / "history.tmp"
            with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows + history)
            tmp.replace(out / "comparison_with_history.csv")
        json_save(out / "complete.json", summary)
        print(out / "comparison.csv")
