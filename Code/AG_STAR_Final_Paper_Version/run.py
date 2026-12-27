"""AG-STAR training and paper evaluation."""

import argparse
from copy import copy
from pathlib import Path

from ag_star.paths import BASELINE_RUN, CVSR_RUN, PROJECT_ROOT, ROOT, STAGED_RUN, dataset_root, runs_root
from ag_star.protocol import DATASETS, GROUPS
from ag_star.training import schedule


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("epochs must be a positive integer")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Train or reuse the baseline FC and run ablations")
    staged = commands.add_parser("train", help="Train the two-stage CVSR model")
    recompute = commands.add_parser("recompute", help="Refine and evaluate CVSR from a staged run")
    evaluate = commands.add_parser("evaluate", help="Evaluate a module combination or the four paper ablations")
    check = commands.add_parser("check", help="Verify paper checkpoints on CPU without reading images")
    commands.add_parser("test", help="Run synthetic and CLI tests")
    prepare = commands.add_parser("prepare-cvmht", help="Convert the authors' GT_txt.zip to paper annotations")
    prepare.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    prepare.add_argument("--archive", type=Path, help="Override Data/CVMHT_AAAI20/GT_txt.zip")

    for cmd in (baseline, staged, recompute, evaluate, check):
        single = cmd in (recompute, evaluate)
        choices = tuple(GROUPS) if single else ("all", *GROUPS)
        cmd.add_argument("--group", choices=choices, required=single, default=None if single else "all")
        cmd.add_argument("--project-root", type=Path, default=PROJECT_ROOT, help="Repository containing Code, Data and Weights")
        cmd.add_argument("--appearance", type=Path, help="Override the backbone for a single dataset")
    baseline.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    baseline.add_argument("--fc-checkpoint", type=Path, help="Reuse an FC matching the requested epoch and protocol")
    baseline.add_argument("--preflight", action="store_true", help="Audit inputs and report FC reuse only")
    staged.add_argument("--source", type=Path, help="Override the baseline output directory")
    recompute.add_argument("--source", type=Path, help="Override the staged training output directory")
    for cmd in (baseline, staged, recompute):
        cmd.add_argument("--epochs", type=positive_int, help="Epochs per phase of this command (individual flags win)")
        cmd.add_argument("--output", type=Path, help="Override this stage's output directory")
    baseline.add_argument("--fc-epochs", type=positive_int, help="FC training budget (default 10, reuse paper FC if omitted)")
    baseline.add_argument("--head-epochs", type=positive_int, help="Baseline head training budget (default 3)")
    staged.add_argument("--base-epochs", type=positive_int, help="Base phase epochs (default 5)")
    staged.add_argument("--cvsr-epochs", type=positive_int, help="Correction phase epochs (default 5)")
    recompute.add_argument("--recompute-epochs", type=positive_int, help="Recomputed CVSR epochs (default 5)")
    evaluate.add_argument("--cvsr", type=int, choices=(0, 1), help="Use CVSR scores (0 off, 1 on)")
    evaluate.add_argument("--tcav", type=int, choices=(0, 1), help="Use TCAV tracking (0 off, 1 on)")
    evaluate.add_argument("--ablation", action="store_true", help="Run all four combinations and save comparison.csv")
    evaluate.add_argument("--check-weights", action="store_true", help="Verify weights only, like check")

    args = parser.parse_args(argv)
    if args.command in ("test", "prepare-cvmht"):
        return args
    args.project_root = args.project_root.resolve()
    if args.group == "all" and (args.appearance or getattr(args, "fc_checkpoint", None)):
        parser.error("Select one dataset when overriding the backbone or FC")
    if args.command == "evaluate":
        explicit = args.cvsr is not None or args.tcav is not None
        if args.ablation and (explicit or args.check_weights):
            parser.error("--ablation cannot be combined with --cvsr, --tcav or --check-weights")
        if explicit:
            args.cvsr = 1 if args.cvsr is None else args.cvsr
            args.tcav = 1 if args.tcav is None else args.tcav
    if args.command == "baseline":
        args.train_fc = args.fc_epochs is not None or args.epochs is not None
        args.fc_epochs = args.fc_epochs or args.epochs or schedule.FC_EPOCHS
        args.head_epochs = args.head_epochs or args.epochs or schedule.HEAD_EPOCHS
    elif args.command == "train":
        args.base_epochs = args.base_epochs or args.epochs or schedule.BASE_EPOCHS
        args.cvsr_epochs = args.cvsr_epochs or args.epochs or schedule.CVSR_EPOCHS
    elif args.command == "recompute":
        args.recompute_epochs = args.recompute_epochs or args.epochs or schedule.RECOMPUTE_EPOCHS
    stages = {"baseline": BASELINE_RUN, "train": STAGED_RUN, "recompute": CVSR_RUN}
    if args.command in stages:
        stage = stages[args.command]
        args.output = (args.output or runs_root(args.project_root) / stage).resolve()
    if args.command in ("train", "recompute") and args.source:
        args.source = args.source.resolve()
        if args.source == args.output:
            parser.error("Choose distinct source and output directories")
    if args.command == "check":
        args.check_weights = True
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "prepare-cvmht":
        from ag_star.prepare_cvmht import prepare_annotations

        dataset = dataset_root(args.project_root, DATASETS["cvmht"])
        archive = args.archive or dataset / "GT_txt.zip"
        prepare_annotations(archive, dataset / "annotations")
        return 0

    if args.command == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1

    import cv2
    import torch

    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.command == "baseline":
        from ag_star.training import baseline
        baseline.run(args)
    elif args.command == "train":
        from ag_star.training import staged
        staged.run(args)
    elif args.command == "recompute":
        from ag_star.training import recompute
        recompute.run(args)
    else:
        from ag_star.evaluation import paper
        for group in GROUPS if args.group == "all" else (args.group,):
            selection = copy(args)
            selection.group = group
            paper.run(selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
