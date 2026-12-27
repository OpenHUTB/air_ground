"""Cache frozen global descriptors and train the original Baseline STAN-FC."""

import random
import time

import torch
from torch.nn import functional as F

from ag_star.data import pack, training_pair
from ag_star.protocol import LEGACY_MANIFESTS, MANIFESTS
from ag_star.runtime import json_save, model_state_hash, torch_read, torch_save
from losses.objective import objective


LEARNING_RATE = 1e-5


@torch.no_grad()
def global_descriptors(model, groups, norms, device):
    if not groups:
        return torch.empty((0, model.width), dtype=torch.float32)
    crops, _, _ = pack(groups, device)
    mean, std = norms
    return torch.cat([
        F.normalize(model.global_features((chunk - mean) / std).float(), dim=-1).cpu()
        for chunk in crops.split(32)
    ])


def cache_global(model, sequences, norms, device, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for sequence in sequences:
        destination = directory / f"{sequence.scene}.pt"
        if destination.is_file():
            print(f"Reusing frozen global features: {sequence.scene}", flush=True)
            continue
        windows = []
        for i in range(0, len(sequence) - 1, 2):
            frame, groups = training_pair(sequence, i, all_views=True)
            if groups:
                sizes = tuple(len(group[1]) for group in groups)
                windows.append((sizes, global_descriptors(model, groups, norms, device)))
            if (i // 2 + 1) % 100 == 0 or i + 2 == len(sequence):
                print(f"Frozen global features {sequence.scene}: {i // 2 + 1}/{len(sequence) // 2}, "
                      f"{len(windows)} valid windows", flush=True)
        torch_save(destination, windows)
    windows = [item for seq in sequences for item in torch_read(directory / f"{seq.scene}.pt")]
    if not windows:
        raise RuntimeError("No eligible STAN-FC training windows")
    json_save(directory / "summary.json",
              {"scenes": len(sequences), "windows": len(windows), "descriptor_width": model.width})
    return windows


def validate_fc_checkpoint(checkpoint, protocol, epochs=None):
    if epochs is None:
        epochs = protocol["epochs"]
    recorded = checkpoint.get("protocol", {})
    expected = dict(protocol)
    dataset = protocol["dataset"]
    if (dataset in LEGACY_MANIFESTS and expected["manifest_sha256"] == MANIFESTS[dataset][1]
            and recorded.get("manifest_sha256") in LEGACY_MANIFESTS[dataset]):
        expected["manifest_sha256"] = recorded["manifest_sha256"]
    # The original FC checkpoint stores the upstream objective identifier.
    if (expected.get("training") == "baseline_objective_all_available_views"
            and recorded.get("training") == "lite_objective_all_available_views"):
        expected["training"] = recorded["training"]
    if recorded != expected or checkpoint.get("epoch") != epochs:
        raise ValueError("FC checkpoint was trained with different inputs or epoch budget")
    if model_state_hash(checkpoint["stan"]) != checkpoint.get("stan_sha256"):
        raise ValueError("FC checkpoint state does not match its saved fingerprint")


def fit_fc(model, sequences, norms, device, out, protocol, seed):
    epochs = protocol["epochs"]
    directory = out / "checkpoints" / "fc"
    last = directory / f"epoch_{epochs:02}.pt"
    if last.is_file():
        value = torch_read(last)
        validate_fc_checkpoint(value, protocol)
        json_save(out / "training" / "fc.json", value["history"])
        return value

    value = None
    for epoch in range(epochs - 1, 0, -1):
        path = directory / f"epoch_{epoch:02}.pt"
        if path.is_file():
            value = torch_read(path)
            validate_fc_checkpoint(value, protocol, epoch)
            break
    windows = cache_global(model, sequences, norms, device, out / "cache" / "fc_global")
    model.stan.train().requires_grad_(True)
    optimizer = torch.optim.Adam(model.stan.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    if value is not None:
        model.stan.load_state_dict(value["stan"], strict=True)
        optimizer.load_state_dict(value["optimizer"])
        scheduler.load_state_dict(value["scheduler"])
        history = value["history"]
        print(f"Resuming STAN-FC from epoch {value['epoch']}", flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        order = list(range(len(windows)))
        random.Random(seed + epoch).shuffle(order)
        start, total = time.perf_counter(), 0.0
        lr = optimizer.param_groups[0]["lr"]
        for step, index in enumerate(order, 1):
            sizes, features = windows[index]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, features.to(device), sizes)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite STAN-FC loss at epoch {epoch}, window {step}")
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            if step % 100 == 0 or step == len(order):
                print(f"STAN-FC epoch {epoch}/{epochs} window {step}/{len(order)} "
                      f"loss={total / step:.6f}", flush=True)
        scheduler.step()
        history.append({"epoch": epoch, "loss": total / len(order), "windows": len(order),
                        "learning_rate": lr, "seconds": time.perf_counter() - start})
        state = model.stan.state_dict()
        value = dict(epoch=epoch, protocol=protocol, stan=state, stan_sha256=model_state_hash(state),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), history=history)
        torch_save(directory / f"epoch_{epoch:02}.pt", value)
        json_save(out / "training" / "fc.json", history)
    model.stan.eval().requires_grad_(False)
    return value
