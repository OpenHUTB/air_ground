"""Same STAN blocks, CVSR scoring and per-view tracking as review.py."""
from time import perf_counter
import torch
from ag_star.evaluation import association
from ag_star.evaluation.scoring import frame_features
from ag_star.runtime import json_save, tracker_api
from ag_star.models.tcav import TCAVConfig, TCAVAssociator


class Reader(association.FrameReader):
    def __init__(self, seq, model, device, head):
        self.head, self.device = head, device
        super().__init__(seq, model, device, native=False)

    def descriptors(self, model, groups, norms):
        if self.head is None:
            return association.global_descriptors(model, groups, norms, self.device).numpy()
        crops, cls = frame_features(model, groups, norms, self.device, trees=False)
        self.prepared = {camera: self.head.prepare(crop) for camera, crop in crops.items()}
        return cls

    def capture(self, module, inputs, output):
        super().capture(module, inputs, output)
        if self.head is None:
            return
        for (left, right), raw in self.blocks.items():
            if raw.size:
                i, j = ([int(det.id) for det in self.locals[v].detections] for v in (left, right))
                scores = self.head(torch.as_tensor(raw, device=self.device),
                                   self.prepared[left].subset(i), self.prepared[right].subset(j))[0]
                self.blocks[left, right] = scores.detach().cpu().numpy()


@torch.inference_mode()
def evaluate(model, head, sequences, norms, device, output):
    directory = output / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    metrics = tracker_api.FullMetrics()
    count, total = 0, sum(map(len, sequences))
    start = perf_counter()
    for seq in sequences:
        cameras = list(seq.paths)
        overhead = next((v for v in ("top", "overhead") if v in cameras), cameras[0])
        engine = TCAVAssociator(TCAVConfig(preferred_view=overhead))
        dimensions = association.image_dimensions(seq)
        tracker = Reader(seq, model, device, head)
        predictions = {camera: [] for camera in cameras}
        try:
            for frame, items in seq:
                inputs = [item for item in items if len(item[1])]
                boxes = {cam: rows for cam, rows, _ in inputs}
                features = tracker.descriptors(model, inputs, norms)
                display, groups, blocks = tracker.read(frame, boxes, features)
                visible = {(v, int(row[1])) for v, rows in display.items() for row in rows}
                ids, _ = engine.step(frame, groups, blocks, dimensions, visible,
                                     features=tracker.matched_features(groups))
                for view, rows in display.items():
                    for _, identity, *box in rows:
                        gid = ids[view, int(identity)]
                        coords = ",".join(f"{x:.4f}" for x in box)
                        predictions[view].append(f"{frame},{gid},{coords},-1,-1,-1,-1\n")
                count += 1
                if count % 100 == 0 or count == total:
                    elapsed = perf_counter() - start
                    eta = elapsed * (total - count) / count
                    print(f"Evaluation {output.name}: {count}/{total}, {seq.scene}, "
                          f"elapsed {elapsed/60:.1f} min, current pass ETA ~{eta/60:.1f} min", flush=True)
        finally:
            tracker.hook.remove()
        for view, rows in predictions.items():
            (directory / f"{seq.scene}_{view}.txt").write_text("".join(rows), encoding="utf8")
        json_save(output / f"{seq.scene}_tcav.json",
                  dict(preferred_view=overhead, events=engine.events, telemetry=dict(engine.telemetry)))
        metrics.add_predictions(seq, directory)
    return dict(**metrics.finish(), frames=count)
