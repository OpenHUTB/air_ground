"""Validate dataset partitions and prepare the frozen appearance model."""

from itertools import combinations
from pathlib import Path

import torch

from ag_star.data import agped_sets, cvmht_sets, mvmhat_sets, partition_record, verify_image_isolation
from ag_star.models.backbone import FrozenAppearance
from ag_star.paths import CONFIGS, dataset_root, paper_files
from ag_star.protocol import (AUTHOR_FC_SHA, DATASETS, FC_SEED, GROUPS,
                              LEGACY_MANIFESTS, MANIFESTS)
from ag_star.runtime import json_hash, model_state_hash, read, sha, torch_read
from ag_star.training.fc import validate_fc_checkpoint


def inventory(args, model, dataset):
    filename, expected = MANIFESTS[dataset]
    manifest = CONFIGS / "manifests" / filename
    manifest_sha = sha(manifest)
    if expected and manifest_sha != expected:
        raise ValueError(f"Split manifest does not match the established protocol: {manifest}")
    root = dataset_root(args.project_root, DATASETS[dataset])
    if dataset == "cvmht":
        fitting, _, testing, audit = cvmht_sets(manifest, root, False, holdout_validation=False)
    else:
        if dataset == "mvmhat":
            fitting, _, testing = mvmhat_sets(manifest, root, False, holdout_validation=False)
        else:
            fitting, testing = agped_sets(manifest, root, False)
        print(f"Verifying {DATASETS[dataset]} training/test image isolation", flush=True)
        audit = {"shared_image_sha256": verify_image_isolation(fitting, testing)}
    for sequence in [*fitting, *testing]:
        sequence.crop_hw = model.backbone.crop_hw
        sequence.resize = model.backbone.resize
    partitions = partition_record({"train": fitting, "test": testing})
    for scene, rows in partitions["train"].items():
        if set(rows["frames"]) & set(partitions["test"].get(scene, {}).get("frames", [])):
            raise ValueError(f"Training and test frame IDs overlap: {scene}")
    audit.update(train_timestamps=sum(map(len, fitting)), test_timestamps=sum(map(len, testing)),
                 camera_pairs={seq.scene: list(map(list, combinations(seq.paths, 2))) for seq in testing})
    return fitting, testing, partitions, audit, manifest_sha


def appearance_path(args, dataset):
    if args.appearance:
        return Path(args.appearance).resolve(strict=True)
    return paper_files(args.project_root, dataset)["backbone"].resolve(strict=True)


def imported_fc(path, model, protocol):
    fingerprint = sha(path)
    if fingerprint == AUTHOR_FC_SHA:
        if protocol["dataset"] != "mvmhat" or protocol["backbone"] != "author":
            raise ValueError("The historical MvMHAT FC requires the historical author ViT")
        # The exact historical artifact includes a legacy NumPy RNG record.
        full = torch.load(path, map_location="cpu", weights_only=False)
        signature = full["signature"]
        if (full["epoch"], signature["weights_sha256"]) != (
                protocol["epochs"], protocol["appearance_sha256"]) or signature["manifest_sha256"] not in (
                protocol["manifest_sha256"], LEGACY_MANIFESTS.get(protocol["dataset"])):
            raise ValueError("The historical FC does not match the chosen appearance weights or split")
        expected = {f"backbone.vit.{k}": v.detach().cpu() for k, v in model.backbone.vit.state_dict().items()}
        if any(not torch.equal(full["model"][k], value) for k, value in expected.items()):
            raise ValueError("The historical FC was paired with different ViT tensors")
        fc = {k.removeprefix("stan."): v for k, v in full["model"].items() if k.startswith("stan.")}
        return fc, fingerprint, full["history"]
    value = torch_read(path)
    validate_fc_checkpoint(value, protocol)
    return value["stan"], fingerprint, value["history"]


def fc_source(args, kind, model, protocol):
    path = args.fc_checkpoint
    if path is None and args.train_fc:
        # Explicit FC budgets train locally or resume a matching local run.
        return None
    if path is None and (not args.appearance or kind == "author"):
        path = paper_files(args.project_root, protocol["dataset"])["fc"]
    if path is None:
        return None
    path = path.resolve(strict=True)
    fc, fingerprint, history = imported_fc(path, model, protocol)
    return dict(path=str(path), sha256=fingerprint, stan=fc, history=history)


def frozen_model(args, dataset, source, settings, device):
    protocol = settings["fc_protocol"]
    kind = GROUPS[dataset]
    appearance = appearance_path(args, dataset)
    if (protocol["dataset"], protocol["backbone"], protocol["appearance_sha256"]) != (
        dataset, kind, sha(appearance)
    ):
        raise ValueError(f"Backbone weights differ from the original run: {appearance}")
    model = FrozenAppearance("imagenet" if kind == "author" else kind, appearance, FC_SEED)
    model.to(device).eval().requires_grad_(False)
    imported = settings["imported_fc"]
    if imported:
        path = Path(imported["path"])
        if not path.is_absolute():
            path = (source / path).resolve(strict=True)
        if sha(path) != imported["sha256"]:
            raise ValueError(f"Imported FC file differs from the original: {path}")
        state, _, _ = imported_fc(path, model, protocol)
    else:
        path = source / "checkpoints/fc" / f"epoch_{protocol['epochs']:02}.pt"
        value = torch_read(path)
        validate_fc_checkpoint(value, protocol)
        state = value["stan"]
    model.stan.load_state_dict(state, strict=True)
    fingerprint = model_state_hash(model.stan.state_dict())
    if fingerprint != read(source / "fc_source.json")["stan_sha256"]:
        raise ValueError("Frozen FC parameters differ from the original run")
    return model, fingerprint


def frozen_inputs(args, dataset, source, settings, device):
    model, fingerprint = frozen_model(args, dataset, source, settings, device)
    protocol = settings["fc_protocol"]
    fitting, testing, partitions, audit, manifest = inventory(args, model, dataset)
    # Only the two verified revisions of the same split are interchangeable.
    allowed_manifests = {MANIFESTS[dataset][1]}
    if dataset in LEGACY_MANIFESTS:
        allowed_manifests.add(LEGACY_MANIFESTS[dataset])
    if (manifest not in allowed_manifests or protocol["manifest_sha256"] not in allowed_manifests
            or json_hash(partitions["train"]) != protocol["train_partition_sha256"]
            or json_hash(partitions["test"]) != settings["test_partition_sha256"]):
        raise ValueError("Train/test split differs from the original run")
    return model, fitting, testing, audit, fingerprint
