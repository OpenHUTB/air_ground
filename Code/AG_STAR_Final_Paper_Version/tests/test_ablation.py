"""Exercise all evaluation paths with synthetic models and temporary outputs."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ag_star.evaluation import paper, results
from ag_star.paths import PAPER_RUN
from ag_star.runtime import json_save, read
from run import parse_args


def options(*flags):
    return parse_args(["evaluate", "--group", "mvmhat", *flags])


class AblationTests(unittest.TestCase):
    def test_switches_and_legacy_command(self):
        self.assertEqual(paper.variants(options()), [(False, True), (True, True)])
        self.assertEqual(paper.variants(options("--tcav", "0")), [(True, False)])
        self.assertEqual(paper.variants(options("--cvsr", "0")), [(False, True)])
        for cvsr, tcav in paper.VARIANTS:
            args = options("--cvsr", str(int(cvsr)), "--tcav", str(int(tcav)))
            self.assertEqual(paper.variants(args), [(cvsr, tcav)])

    def test_routes_to_the_correct_tracker(self):
        for cvsr, tcav in paper.VARIANTS:
            head = object() if cvsr else None
            dest = Path("runs") / paper.VARIANTS[cvsr, tcav]
            with patch.object(paper.tracking, "evaluate") as tracking, patch.object(
                    paper.scoring, "evaluate", return_value={dest.name: {}}) as scoring:
                paper.infer("model", head, [], None, "cpu", dest, tcav)
                if tcav:
                    scoring.assert_not_called()
                    tracking.assert_called_once_with("model", head, [], None, "cpu", dest)
                else:
                    tracking.assert_not_called()
                    scoring.assert_called_once_with("model", [], {dest.name: head}, None, "cpu", dest.parent)

    @patch("builtins.print")
    def test_fresh_ablation_and_single_baseline_without_cvsr(self, _print):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {"metadata": root, "fc": root / "fc.pt", "cvsr": root / "head.pt"}
            json_save(root / "settings.json", dict(
                imported_fc={"path": "fc.pt"}, device="cuda", test_partition_sha256="split",
                fc_protocol={"epochs": 10, "appearance_sha256": "appearance"}))
            json_save(root / "paper_evaluation.json", {"mvmhat": dict(
                epoch=3, timepoints=1, fc_sha256="fc", cvsr_sha256="head", test_partition="split")})
            head = object()
            seq = Mock(scene="1", paths={"top": None})
            seq.__len__ = Mock(return_value=1)
            calls = []

            def infer(model, active, test, norms, device, dest, tcav):
                calls.append((active is head, tcav))
                (dest / "predictions").mkdir()
                (dest / "predictions/1_top.txt").touch()
                if tcav:
                    json_save(dest / "1_tcav.json", {"events": [], "telemetry": {}})
                return dict(combined=dict.fromkeys(paper.METRICS, 0.5), by_scene={"1": {}}, frames=1)

            with patch.multiple(paper, CONFIGS=root, runs_root=Mock(return_value=root),
                                weights_root=Mock(return_value=root),
                                paper_files=Mock(return_value=files), sha=Mock(return_value="head"),
                                frozen_inputs=Mock(return_value=(Mock(), [], [seq], {}, "fc")),
                                load_cvsr=Mock(return_value=head), infer=infer,
                                software_hash=Mock(return_value="code")), patch.object(
                                    paper.torch.cuda, "is_available", return_value=True):
                paper.run(options("--ablation"))
                self.assertEqual(calls, list(paper.VARIANTS))
                group = root / PAPER_RUN / "mvmhat_author"
                path = group / "Ablation"
                with (path / "comparison.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r["method"] for r in rows], list(paper.VARIANTS.values()))
                self.assertEqual([(int(r["CVSR"]), int(r["TCAV"])) for r in rows], calls)
                self.assertEqual(len(read(path / "complete.json")["evaluations"]), 4)
                paper.run(options("--ablation"))
                self.assertEqual(len(calls), 4)
                # With no switches, combine the archived rows with two new TCAV runs.
                baseline = dict(method="Baseline", phase="baseline", phase_epoch=0, cvsr_epoch=0,
                                fc_epoch=10, test_timepoints=1, **dict.fromkeys(paper.METRICS, .4))
                candidates = [dict(baseline, method="CVSR", phase="cvsr", phase_epoch=n,
                                   cvsr_epoch=5+n, AIDF1=score)
                              for n, score in [(1, .41), (3, .45), (5, .43)]]
                results.save_comparison(root, [baseline, *candidates])
                json_save(root / "complete.json", dict(
                    best=candidates[1], best_cvsr_epoch=3,
                    baseline_review=dict(baseline, method="Baseline+Association-Review"),
                    cvsr_review=dict(candidates[1], method="CVSR+Association-Review")))
                paper.run(options())
                self.assertEqual(calls[4:], [(False, True), (True, True)])
                summary = paper.read_rows(group / "comparison.csv")
                self.assertEqual([r["method"] for r in summary], list(paper.VARIANTS.values()))
                self.assertEqual([r["cvsr_epoch"] for r in summary], ["0", "0", "8", "8"])
                self.assertEqual(len(paper.read_rows(group / "comparison_with_history.csv")), 6)
                selected = read(group / "selected_cvsr.json")
                self.assertEqual(selected["path"], "Weights/head.pt")
                self.assertEqual(selected["cvsr_result"]["method"], "Baseline+CVSR")
                self.assertEqual(read(group / "complete.json")["baseline_tcav"]["method"], "Baseline+TCAV")
                files.pop("cvsr")
                paper.run(options("--cvsr", "0", "--tcav", "0"))
                self.assertEqual(calls[-1], (False, False))
                self.assertEqual(paper.load_cvsr.call_count, 3)
                self.assertTrue((group / "Single/Baseline/metrics.json").exists())

    def test_check_published_cvsr_before_loading(self):
        reference = dict(epoch=3, cvsr_sha256="published")
        with patch.object(paper, "sha", return_value="different"), patch.object(
                paper, "torch_read") as load:
            with self.assertRaisesRegex(ValueError, "CVSR checkpoint changed"):
                paper.load_cvsr(Path("head.pt"), "fc", reference, {}, "cpu")
            load.assert_not_called()

    def test_paper_order_and_named_comparison(self):
        self.assertEqual(list(paper.VARIANTS.values()), [
            "Baseline", "Baseline+TCAV", "Baseline+CVSR", "CVSR+TCAV"])
        rows = [dict(method=m, AIDF1=v) for m, v in zip(
            paper.VARIANTS.values(), (0.5, 0.64, 0.6, 0.7))]
        self.assertAlmostEqual(paper.compare(rows)["delta_vs_cvsr_pp"], 10)
        self.assertAlmostEqual(paper.compare(rows[::-1])["delta_vs_tcav_pp"], 6)

    @patch("builtins.print")
    def test_distinct_baseline_and_association_results(self, _print):
        data = dict(frames=1, combined=dict.fromkeys(paper.METRICS, .5))
        other = dict(frames=1, combined=dict(data["combined"], AIDF1=.4))
        with TemporaryDirectory() as tmp, patch.object(
                results, "evaluate", return_value={"Baseline": data}) as scoring, patch.object(
                results, "evaluate_association", return_value=other) as association:
            out = Path(tmp)
            rows = [results.score_stage(stage, 10, None, [[1]], None, "cpu", out, fc_epoch=10)
                    for stage in ("Baseline", "Association")]
            scoring.assert_called_once()
            association.assert_called_once()
            results.write_comparison(out, rows)
            stored = results.original_baselines(out, 1, 10)
            self.assertEqual([(r["method"], float(r["AIDF1"])) for r in stored],
                             [("Baseline", .5), ("Association", .4)])
            for row in rows:
                self.assertTrue((out / "test" / row["method"] / "epoch_10/metrics.json").is_file())
