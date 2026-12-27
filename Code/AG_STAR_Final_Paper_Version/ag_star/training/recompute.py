"""Train and evaluate CVSR with fine-grained FC rescoring."""

from pathlib import Path

import torch

from ag_star.evaluation.results import original_baselines, save_comparison, score_stage
from ag_star.evaluation.review import METHOD, evaluate as evaluate_review
from ag_star.inputs import frozen_inputs
from ag_star.paths import STAGED_RUN, relative_path, runs_root
from ag_star.protocol import GROUPS, METRICS
from ag_star.runtime import (bind_settings, json_hash, json_save, locked, model_state_hash,
                             read, sha, software_hash, torch_read)
from ag_star.training.head import head_at
from ag_star.training.recomputed_training import train
from ag_star.training.schedule import evaluation_epochs
from ag_star.training.staged_training import cache_reference
from ag_star.training.supervision import cached_supervision, training_inputs


def base_results(previous, count, fc_sha, fc_epoch, tested_epochs):
    tested = []
    for epoch in tested_epochs:
        checkpoint = previous / "base/checkpoints" / f"epoch_{epoch:02}.pt"
        saved = torch_read(checkpoint)
        if (saved.get("phase"), saved.get("epoch"), saved.get("initial_stan_sha256")) != ("base", epoch, fc_sha):
            raise ValueError(f"Foundation checkpoint does not match the frozen FC: {checkpoint}")
        marker = previous / "base/test/CVSR" / f"epoch_{epoch:02}" / "metrics.json"
        metrics = read(marker)
        tested.append((metric_row("CVSR", "base", epoch, epoch, count, metrics, fc_epoch), checkpoint))
    return tested


def metric_row(method, phase, phase_epoch, total_epoch, count, result, fc_epoch):
    if result["frames"] != count:
        raise ValueError(f"{method} scored {result['frames']} of {count} test timepoints")
    return dict(method=method, phase=phase, phase_epoch=phase_epoch, cvsr_epoch=total_epoch,
                fc_epoch=fc_epoch, test_timepoints=count,
                **{key: result["combined"][key] for key in METRICS})


def best_result(tested):
    return max(tested, key=lambda entry: (entry[0]["AIDF1"], -entry[0]["phase_epoch"]))


def previous_supervision(source, previous, output, model, fitting, norms, device):
    receipt = read(previous / "training_inputs.json")
    cached = cached_supervision((previous / receipt["cache"]).resolve().parent.parent)
    if cached is None:
        cached = training_inputs(source, output, model, fitting, norms, device)
    paths, labels, stats = cached
    if ([path.name for path in paths] != receipt["windows"]
            or json_hash(stats) != receipt["label_summary"]):
        raise ValueError("Training windows or pseudo-label summary differ from the staged run")
    json_save(output / "pseudo_label_sources.json", stats)
    return paths, labels, receipt


def frozen_reference(previous, output, head, paths, labels, receipt, fc_sha, device):
    signature = dict(teacher=model_state_hash(head.state_dict()), frozen_fc=fc_sha,
                     label_summary=receipt["label_summary"])
    old = previous / "cache/cvsr_reference"
    files = {path: old / path.name for path in paths}
    if (old.joinpath("settings.json").is_file() and read(old / "settings.json") == signature
            and old.joinpath("summary.json").is_file()
            and all(path.is_file() and path.stat().st_size for path in files.values())):
        return files, read(old / "summary.json")
    directory = output / "cache/cvsr_reference"
    bind_settings(directory / "settings.json", signature)
    return cache_reference(head, paths, labels, directory, device)


def score_review(directory, reusable, model, head, testing, norms, device, test_sha, fc_sha, cvsr_sha):
    name = f"Baseline+{METHOD}" if head is None else f"CVSR+{METHOD}"
    signature = dict(method=name, test_partition=test_sha, fc_sha256=fc_sha,
                     cvsr_sha256=cvsr_sha, tracklet_review=True)
    bind_settings(directory / "settings.json", signature)
    marker = directory / "metrics.json"
    if marker.is_file():
        return read(marker)
    if (reusable is not None and (reusable / "metrics.json").is_file()
            and (reusable / "settings.json").is_file()
            and read(reusable / "settings.json") == signature):
        print(f"Reusing {name} evaluation from {reusable}", flush=True)
        result = read(reusable / "metrics.json")
        json_save(directory / "reused_from.json", {"directory": relative_path(reusable, directory)})
    else:
        print(f"Evaluating {name}", flush=True)
        result = evaluate_review(model, head, testing, norms, device, directory)
    if result["frames"] != sum(map(len, testing)):
        raise ValueError(f"Incomplete association review: {directory}")
    json_save(marker, result)
    return result


def run(args):
    dataset = args.group
    folder = f"{dataset}_{GROUPS[dataset]}"
    runs = runs_root(args.project_root)
    previous = (args.source or runs / STAGED_RUN) / folder
    output = args.output / folder
    existing = read(previous / "settings.json")
    source = (previous / existing["source"]).resolve()
    if output.resolve() in (source.resolve(), previous.resolve()):
        raise ValueError("Use a distinct output directory for recomputed CVSR")
    settings = read(source / "settings.json")
    fc_epoch = settings["fc_protocol"]["epochs"]
    # Old staged runs used one shared test schedule for both phases.
    tested_epochs = existing.get("base_test_epochs") or existing["test_epochs"]
    if json_hash(settings) != existing["source_settings"]:
        raise ValueError(f"Original experiment settings changed: {source}")
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Activate the original server GPU environment")
    with locked(output / ".lock"):
        model, fitting, testing, audit, fc_sha = frozen_inputs(args, dataset, source, settings, device)
        if fc_sha != existing["fc_sha256"]:
            raise ValueError("FC differs from the staged run")
        norms = model.norms(device)
        count = sum(map(len, testing))
        test_sha = settings["test_partition_sha256"]
        base = base_results(previous, count, fc_sha, fc_epoch, tested_epochs)
        initial_row, initial_file = best_result(base)
        bind_settings(output / "settings.json", dict(
            previous=relative_path(previous, output), previous_sha=json_hash(existing),
            implementation=software_hash(),
            fc_sha256=fc_sha, test_partition=test_sha, base_epoch=initial_row["phase_epoch"],
            base_sha256=sha(initial_file), optimizer="new_adamw",
            cvsr_epochs=args.recompute_epochs, test_epochs=evaluation_epochs(args.recompute_epochs), review=METHOD,
            intervention_fc="recompute_candidate_subset", selection="new_cvsr_test_AIDF1"))
        json_save(output / "split_audit.json", audit)
        print(f"{dataset}: using base epoch {initial_row['phase_epoch']}, "
              f"AIDF1={initial_row['AIDF1']:.2%}", flush=True)
        paths, labels, receipt = previous_supervision(source, previous, output, model, fitting, norms, device)
        initial = torch_read(initial_file)
        seed = settings["cvsr_seed"]
        teacher = head_at("CVSR", initial, seed, device).requires_grad_(False)
        refs, stats = frozen_reference(previous, output, teacher, paths, labels, receipt, fc_sha, device)
        json_save(output / "reference_stats.json", stats)
        del teacher

        rows = original_baselines(source, count, fc_epoch) + [row for row, _ in base]
        cvsr = []

        def report(epoch, head, checkpoint):
            row = score_stage("CVSR", epoch, model, testing, norms, device, output / "cvsr",
                              fc_epoch=fc_epoch, head=head)
            row.update(phase="cvsr", phase_epoch=epoch, cvsr_epoch=initial_row["phase_epoch"] + epoch)
            cvsr.append((row, checkpoint))
            save_comparison(output, rows + [row for row, _ in cvsr])

        train(model.stan, paths, labels, refs, output / "cvsr", device, seed, initial, report,
              epochs=args.recompute_epochs)
        rows.extend(row for row, _ in cvsr)
        best, checkpoint = best_result(cvsr)
        print(f"Best recomputed CVSR epoch {best['phase_epoch']}: AIDF1={best['AIDF1']:.2%}", flush=True)

        reusable = runs / "Association_Review" / folder / "review"
        review = score_review(output / "review", reusable, model, None, testing, norms, device, test_sha, fc_sha, None)
        rows.append(metric_row(f"Baseline+{METHOD}", "baseline", 0, 0, count, review, fc_epoch))
        save_comparison(output, rows)

        head = head_at("CVSR", torch_read(checkpoint), seed, device).requires_grad_(False)
        combo = score_review(output / "cvsr-review" / f"cvsr_epoch_{best['phase_epoch']:02}", None,
                             model, head, testing, norms, device, test_sha, fc_sha, sha(checkpoint))
        rows.append(metric_row(f"CVSR+{METHOD}", "cvsr", best["phase_epoch"], best["cvsr_epoch"],
                               count, combo, fc_epoch))
        save_comparison(output, rows)
        json_save(output / "complete.json", dict(
            base_epoch=initial_row["phase_epoch"], best_cvsr_epoch=best["phase_epoch"],
            best_checkpoint=relative_path(checkpoint, output), best=best, baseline_review=rows[-2], cvsr_review=rows[-1]))
        print(output / "comparison.csv", flush=True)
