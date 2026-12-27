"""Train the score head and then refine candidate scores with CVSR."""

from pathlib import Path
from unittest.mock import patch

import torch

from ag_star.evaluation import association
from ag_star.evaluation.results import original_baselines, save_comparison, score_stage
from ag_star.evaluation.scoring import frame_features
from ag_star.inputs import frozen_inputs
from ag_star.paths import BASELINE_RUN, paper_files, relative_path, runs_root
from ag_star.protocol import GROUPS, METRICS, CVSR_SEED
from ag_star.runtime import (bind_settings, json_hash, json_save, locked, model_state_hash,
                             read, sha, software_hash, torch_read)
from ag_star.training.head import LEARNING_RATE as CVSR_LR, head_at
from ag_star.training.schedule import evaluation_epochs
from ag_star.training.staged_training import cache_reference, train_phase
from ag_star.training.supervision import training_inputs


def evaluate_combination(model, head, testing, norms, device, directory):
    prepared = {}

    def descriptors(model, groups, norms, device):
        crops, cls = frame_features(model, groups, norms, device, trees=False)
        prepared.clear()
        prepared.update({camera: head.prepare(crop) for camera, crop in crops.items()})
        return torch.from_numpy(cls)

    class CVSRFrameReader(association.FrameReader):
        def capture(self, module, inputs, output):
            super().capture(module, inputs, output)
            for (left, right), raw in self.blocks.items():
                if raw.size:
                    indices = ([int(det.id) for det in self.locals[camera].detections] for camera in (left, right))
                    i, j = indices
                    base = torch.as_tensor(raw, device=device)
                    scores = head(base, prepared[left].subset(i), prepared[right].subset(j))[0]
                    self.blocks[left, right] = scores.detach().cpu().numpy()

    with patch.multiple(association, FrameReader=CVSRFrameReader, global_descriptors=descriptors):
        return association.evaluate_association(model, testing, norms, device, directory)


def run_group(args, dataset):
    folder = f"{dataset}_{GROUPS[dataset]}"
    source = (args.source or runs_root(args.project_root) / BASELINE_RUN) / folder
    if args.source is None and not source.exists():
        files = paper_files(args.project_root, dataset)
        if files:
            source = files["metadata"]
    output = args.output / folder
    if source.resolve() == output.resolve():
        raise ValueError("Choose distinct source and output directories")
    settings = read(source / "settings.json")
    expected = dict(cvsr_seed=CVSR_SEED, cvsr_lr=CVSR_LR,
                    cvsr_labels="double_frame_and_short_track", cvsr_base="full_candidate_scores",
                    trainable_cvsr="head_only", cameras="all_pairs", association_level=6)
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Source recipe differs from the experiment to reproduce: {source}")
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the original server environment.")
    with locked(output / ".lock"):
        model, fitting, testing, audit, fingerprint = frozen_inputs(args, dataset, source, settings, device)
        norms = model.norms(device)
        count = sum(map(len, testing))
        fc_epoch = settings["fc_protocol"]["epochs"]
        rows = original_baselines(source, count, fc_epoch)
        # Bind the experiment before creating anything that may be reused.
        bind_settings(output / "settings.json", dict(
            source=relative_path(source, output), source_settings=json_hash(settings),
            source_baselines=json_hash(rows), implementation=sha(Path(__file__)),
            upstream=software_hash(), fc_sha256=fingerprint,
            base_epochs=args.base_epochs, cvsr_epochs=args.cvsr_epochs,
            base_test_epochs=evaluation_epochs(args.base_epochs),
            cvsr_test_epochs=evaluation_epochs(args.cvsr_epochs),
            phase_two="cvsr_only", reference=f"frozen_base_epoch_{args.base_epochs:02}",
            new_optimizer_at_transition=True))
        json_save(output / "split_audit.json", audit)
        paths, labels, stats = training_inputs(source, output, model, fitting, norms, device)
        bind_settings(output / "training_inputs.json", dict(
            windows=[path.name for path in paths], cache=relative_path(paths[0].parent, output), label_summary=json_hash(stats)))
        json_save(output / "pseudo_label_sources.json", stats)
        for name, first, second in (
            ("Base", "double_frame_positives", "added_positives"),
            ("CVSR", "cvsr_double_frame_positives", "cvsr_added_positives"),
        ):
            dual, short = stats[first], stats[second]
            total = max(1, dual + short)
            print(f"{name} labels: double-frame={dual:,} ({dual / total:.2%}), "
                  f"short-track={short:,} ({short / total:.2%})", flush=True)

        tested = []

        def evaluate_epoch(phase, epoch, head, checkpoint):
            phase_dir = output / phase
            marker = phase_dir / "test/CVSR" / f"epoch_{epoch:02}" / "metrics.json"
            was_evaluated = marker.is_file()
            print(f"{dataset} {phase} test at epoch {epoch}", flush=True)
            row = score_stage("CVSR", epoch, model, testing, norms, device, phase_dir,
                              fc_epoch=fc_epoch, head=head)
            global_epoch = epoch if phase == "base" else args.base_epochs + epoch
            row.update(phase=phase, phase_epoch=epoch, cvsr_epoch=global_epoch)
            rows.append(row)
            tested.append((row, checkpoint))
            if not was_evaluated or not (output / "comparison.csv").is_file():
                save_comparison(output, rows)

        base = train_phase("base", model.stan, paths, labels, {}, output / "base", device,
                           CVSR_SEED, evaluate_epoch, epochs=args.base_epochs)
        teacher = head_at("CVSR", base, CVSR_SEED, device).requires_grad_(False)
        reference_dir = output / "cache/cvsr_reference"
        bind_settings(reference_dir / "settings.json", dict(
            teacher=model_state_hash(teacher.state_dict()), frozen_fc=fingerprint,
            label_summary=json_hash(stats)))
        references, reference_stats = cache_reference(teacher, paths, labels, reference_dir, device)
        print(f"Reference wrong or tied: CVSR={reference_stats['cvsr_wrong_or_tied']:,}, "
              f"FC={reference_stats['fc_wrong_or_tied']:,} / {reference_stats['comparisons']:,}", flush=True)
        del teacher
        train_phase("cvsr", model.stan, paths, labels, references, output / "cvsr", device,
                    CVSR_SEED, evaluate_epoch, epochs=args.cvsr_epochs, initial=base)

        best, best_file = max(tested, key=lambda item: (item[0]["AIDF1"], -item[0]["cvsr_epoch"]))
        print(f"Best observed CVSR: {best['phase']} epoch {best['phase_epoch']}, AIDF1={best['AIDF1']:.2%}", flush=True)
        head = head_at("CVSR", torch_read(best_file), CVSR_SEED, device)
        combo = output / "cvsr_association_best" / best["phase"] / f"epoch_{best['phase_epoch']:02}"
        bind_settings(combo / "settings.json", dict(
            cvsr_sha256=sha(best_file), fc_sha256=fingerprint,
            test_partition=settings["test_partition_sha256"], association_level=6))
        marker = combo / "metrics.json"
        result = read(marker) if marker.is_file() else evaluate_combination(model, head, testing, norms, device, combo)
        if result["frames"] != count:
            raise ValueError("CVSR+Association did not cover the complete test split")
        if not marker.is_file():
            json_save(marker, result)
        combined = dict(best, method="CVSR+Association", **{key: result["combined"][key] for key in METRICS})
        save_comparison(output, [*rows, combined])
        json_save(output / "complete.json", dict(
            tested_cvsr_epochs=len(tested), best_checkpoint=relative_path(best_file, output), best=best, cvsr_association=combined))
        print(f"CVSR+Association: AIDF1={combined['AIDF1']:.2%}, IDF1={combined['IDF1']:.2%}", flush=True)
        print(output / "comparison.csv", flush=True)


def run(args):
    for dataset in GROUPS if args.group == "all" else (args.group,):
        run_group(args, dataset)
