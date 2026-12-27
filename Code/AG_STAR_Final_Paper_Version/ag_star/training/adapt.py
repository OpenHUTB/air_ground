"""Optional CVMHT Baseline adaptation using the existing self-supervised objective."""
import random

import torch

from ag_star.data import pack, training_pairs
from ag_star.runtime import model_state_hash, torch_read, torch_save
from losses.objective import objective

EPOCHS = 15


def adapt(model, sequences, norms, device, directory, signature, seed, smoke):
    directory.mkdir(parents=True, exist_ok=True)
    epochs = 1 if smoke else EPOCHS
    checkpoint = directory / f"epoch_{epochs:02}.pt"
    if checkpoint.is_file():
        value = torch_read(checkpoint)
        if value["signature"] != signature or value["epoch"] != epochs:
            raise ValueError(f"Adaptation checkpoint does not match the requested protocol: {checkpoint}")
        print(f"Reusing CVMHT adaptation {checkpoint}", flush=True)
        model.load_state_dict(value["model"], strict=True)
        return checkpoint
    model.requires_grad_(False)
    last_blocks = list(model.backbone.vit.blocks)[-2:]
    for module in (*last_blocks, model.backbone.vit.norm, model.stan):
        module.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 1e-6},
        {"params": list(model.stan.parameters()), "lr": 1e-5},
    ])
    mean, std = norms
    for epoch in range(1, epochs + 1):
        dest = directory / f"epoch_{epoch:02}.pt"
        if dest.is_file():
            state = torch_read(dest)
            if state["signature"] != signature or state["epoch"] != epoch:
                raise ValueError(f"Wrong CVMHT adaptation checkpoint: {dest}")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            continue
        model.train()
        positions = list(range(len(sequences)))
        random.Random(seed + epoch).shuffle(positions)
        total, count = 0., 0
        for scene, frame, groups in training_pairs([sequences[i] for i in positions], all_views=True):
            if not groups:
                continue
            crops, _, sizes = pack(groups, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                cls = torch.cat([model((batch - mean) / std) for batch in crops.split(32)])
            loss = objective(model, cls.float(), sizes)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite CVMHT adaptation loss at {scene}/{frame}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
            count += 1
            if count % 100 == 0:
                print(f"CVMHT adaptation {epoch}/{epochs} windows={count} loss={total/count:.6f}", flush=True)
        if not count:
            raise RuntimeError("No CVMHT adaptation windows with synchronized crops")
        torch_save(dest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                              signature=signature, loss=total / count, windows=count,
                              model_sha256=model_state_hash(model.state_dict())))
        print(f"CVMHT adaptation epoch {epoch}/{epochs} complete", flush=True)
    return checkpoint
