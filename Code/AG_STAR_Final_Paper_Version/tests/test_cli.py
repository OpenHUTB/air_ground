"""Check command defaults and dataset paths without accessing the real datasets."""

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from ag_star.paths import dataset_root
from run import parse_args


class CommandTests(unittest.TestCase):
    def assert_invalid(self, *argv):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
            parse_args(argv)
        self.assertEqual(failure.exception.code, 2)

    def test_check_all_by_default(self):
        args = parse_args(["check"])
        self.assertTrue(args.check_weights)
        self.assertEqual(args.group, "all")

    def test_full_evaluation_is_explicit(self):
        self.assert_invalid("evaluate")
        args = parse_args(["evaluate", "--group", "cvmht"])
        self.assertFalse(args.check_weights)

    def test_no_multi_dataset_weight_override(self):
        self.assert_invalid("baseline", "--fc-checkpoint", "single.pt")
        self.assert_invalid("train", "--appearance", "single.pth")

    def test_training_source_and_output_must_differ(self):
        self.assert_invalid("train", "--source", "same", "--output", "same")

    def test_outputs_are_separate_from_checkpoints(self):
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            project = base
            targets = [parse_args([cmd, "--project-root", str(project)]).output
                       for cmd in ("baseline", "train")]
            self.assertNotEqual(*targets)
            for target in targets:
                self.assertEqual(target.parent, base / "Experiment_Results" / "Runs")

    def test_dataset_layouts_and_precedence(self):
        with TemporaryDirectory() as temp:
            project = Path(temp)
            name = "AGPedTrack-Sim"
            flat = project / "Data" / name
            nested = flat / name
            (nested / "1").mkdir(parents=True)
            self.assertEqual(dataset_root(project, name), nested)
            (flat / "1").mkdir()
            self.assertEqual(dataset_root(project, name), flat)

    def test_paper_epoch_defaults(self):
        baseline = parse_args(["baseline"])
        train = parse_args(["train"])
        recompute = parse_args(["recompute", "--group", "mvmhat"])
        self.assertFalse(baseline.train_fc)
        self.assertEqual((baseline.fc_epochs, baseline.head_epochs, train.base_epochs,
                          train.cvsr_epochs, recompute.recompute_epochs), (10, 3, 5, 5, 5))

    def test_phase_flags_override_common_epoch_count(self):
        baseline = parse_args(["baseline", "--epochs", "7", "--fc-epochs", "2"])
        self.assertEqual((baseline.fc_epochs, baseline.head_epochs), (2, 7))
        self.assertTrue(baseline.train_fc)
        self.assertFalse(parse_args(["baseline", "--head-epochs", "4"]).train_fc)
        train = parse_args(["train", "--epochs", "4", "--cvsr-epochs", "2"])
        self.assertEqual((train.base_epochs, train.cvsr_epochs), (4, 2))
        rec = parse_args(["recompute", "--group", "cvmht", "--epochs", "8", "--recompute-epochs", "3"])
        self.assertEqual(rec.recompute_epochs, 3)

    def test_invalid_training_budgets(self):
        self.assert_invalid("train", "--epochs", "0")
        self.assert_invalid("baseline", "--fc-epochs", "-2")
        self.assert_invalid("recompute", "--group", "mvmhat", "--recompute-epochs", "1.5")

    def test_checkpoint_schedule_includes_last_epoch(self):
        from ag_star.training.schedule import evaluation_epochs

        self.assertEqual(evaluation_epochs(1), [1])
        self.assertEqual(evaluation_epochs(4), [1, 3, 4])
        self.assertEqual(evaluation_epochs(5), [1, 3, 5])
        self.assertEqual(evaluation_epochs(6), [1, 3, 5, 6])

    def test_conflicting_evaluation_flags(self):
        cmd = ["evaluate", "--group", "mvmhat"]
        self.assert_invalid(*cmd, "--tcav", "2")
        self.assert_invalid(*cmd, "--ablation", "--cvsr", "0")
        self.assert_invalid(*cmd, "--ablation", "--check-weights")
