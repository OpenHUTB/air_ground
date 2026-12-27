"""Train or reuse the baseline FC and run the scoring ablations."""

import torch

from ag_star.evaluation.results import score_stage, write_comparison
from ag_star.inputs import appearance_path, fc_source, inventory
from ag_star.models.backbone import FrozenAppearance
from ag_star.paths import relative_path
from ag_star.protocol import AUTHOR_VIT_SHA, DATASETS, FC_SEED, GROUPS, CVSR_SEED
from ag_star.runtime import (bind_settings, json_hash, json_save, locked, model_state_hash,
                             sha, software_hash, torch_read)
from ag_star.training.cache import build_training_cache
from ag_star.training.fc import LEARNING_RATE as FC_LR, fit_fc, validate_fc_checkpoint
from ag_star.training.head import LEARNING_RATE as CVSR_LR, head_at, train_epoch
from ag_star.training.tracklet import build_tracklet_cache


def run_group(args, dataset, device, source_hash):
    kind = GROUPS[dataset]
    appearance = appearance_path(args, dataset)
    appearance_sha = sha(appearance)
    if kind == "author" and appearance_sha != AUTHOR_VIT_SHA:
        raise ValueError("MvMHAT requires the frozen author ViT paired with the 57.62% Baseline")
    model = FrozenAppearance("imagenet" if kind == "author" else kind, appearance, FC_SEED)
    model.to(device).eval().requires_grad_(False)
    norms = model.norms(device)
    fitting, testing, partitions, audit, manifest_sha = inventory(args, model, dataset)
    print(f"{DATASETS[dataset]}: {audit['train_timestamps']} training / {audit['test_timestamps']} test "
          f"synchronized frames, backbone {kind}", flush=True)
    protocol = dict(dataset=dataset, backbone=kind, appearance_sha256=appearance_sha,
                    manifest_sha256=manifest_sha, train_partition_sha256=json_hash(partitions["train"]),
                    crop_hw=list(model.backbone.crop_hw), normalization=list(map(list, (model.backbone.mean, model.backbone.std))),
                    training="baseline_objective_all_available_views", learning_rate=FC_LR,
                    seed=FC_SEED, epochs=args.fc_epochs)
    source = fc_source(args, kind, model, protocol)
    out = args.output / f"{dataset}_{kind}"
    local = out / "checkpoints/fc" / f"epoch_{args.fc_epochs:02}.pt"
    if args.preflight:
        if local.is_file() and not source:
            validate_fc_checkpoint(torch_read(local), protocol)
        reused = source["path"] if source else local if local.is_file() else None
        plan = f"reuse {reused}" if reused else f"train {args.fc_epochs} epochs"
        print(f"FC plan: {plan}, head epochs: {args.head_epochs}", flush=True)
        return

    with locked(out / ".lock"):
        provenance = (dict(path=relative_path(source["path"], out), sha256=source["sha256"])
                      if source else None)
        settings = dict(software_sha256=source_hash, fc_protocol=protocol, imported_fc=provenance,
                        test_partition_sha256=json_hash(partitions["test"]), cvsr_epochs=args.head_epochs,
                        cvsr_lr=CVSR_LR, cvsr_seed=CVSR_SEED, cvsr_labels="double_frame_and_short_track",
                        cvsr_base="full_candidate_scores",
                        trainable_cvsr="head_only", cameras="all_pairs", device=str(device), association_level=6)
        bind_settings(out / "settings.json", settings)
        if (out / "complete.json").is_file() and (out / "comparison.csv").is_file():
            print(f"Reusing completed {DATASETS[dataset]}: {out / 'comparison.csv'}", flush=True)
            return
        json_save(out / "split_audit.json", audit)
        if source:
            print(f"Reusing epoch-{args.fc_epochs} FC: {source['path']}", flush=True)
            value = source
            json_save(out / "training" / "fc.json", value["history"])
        else:
            value = fit_fc(model, fitting, norms, device, out, protocol, FC_SEED)
        model.stan.load_state_dict(value["stan"], strict=True)
        model.stan.eval().requires_grad_(False)
        for parameter in model.stan.parameters():
            parameter.grad = None
        fingerprint = model_state_hash(model.stan.state_dict())
        json_save(out / "fc_source.json", {"epoch": args.fc_epochs, "stan_sha256": fingerprint, "imported": provenance})

        rows = [score_stage("Baseline", args.fc_epochs, model, testing, norms, device, out, fc_epoch=args.fc_epochs)]
        write_comparison(out, rows)
        paths = build_training_cache(model, fitting, norms, device, out / "cache/double_frame", trees=False)
        labels, stats = build_tracklet_cache(model, fitting, norms, device, paths, out / "cache/supervision",
                                             version="CVSR")
        json_save(out / "pseudo_label_sources.json", stats)
        previous = None
        for epoch in range(1, args.head_epochs + 1):
            previous = train_epoch("CVSR", model.stan, paths, {}, labels, out / "checkpoints/cvsr", previous,
                                   epoch, CVSR_SEED, device, epochs=args.head_epochs)
            json_save(out / "training" / "cvsr" / f"epoch_{epoch:02}.json", previous["training"])
            head = head_at("CVSR", previous, CVSR_SEED, device)
            rows.append(score_stage("CVSR", epoch, model, testing, norms, device, out,
                                    fc_epoch=args.fc_epochs, head=head))
            write_comparison(out, rows)
        if model_state_hash(model.stan.state_dict()) != fingerprint:
            raise RuntimeError("Frozen FC changed during head training")
        rows.append(score_stage("Association", args.fc_epochs, model, testing, norms, device, out, fc_epoch=args.fc_epochs))
        write_comparison(out, rows)
        json_save(out / "complete.json", {"rows": len(rows), "fc_epoch": args.fc_epochs, "cvsr_epochs": args.head_epochs})
        print(f"Completed {DATASETS[dataset]}: {out / 'comparison.csv'}", flush=True)


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the server GPU environment.")
    source_hash = software_hash()
    for dataset in DATASETS if args.group == "all" else (args.group,):
        run_group(args, dataset, device, source_hash)
