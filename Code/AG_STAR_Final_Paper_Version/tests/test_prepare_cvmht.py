"""Test CVMHT preprocessing with synthetic data only."""

import hashlib
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from ag_star import prepare_cvmht
from run import main, parse_args


class AnnotationTests(unittest.TestCase):
    def test_conversion_only_shifts_identity_and_normalizes_line_endings(self):
        data = b"4,0,20,30,4,7,-1,-1,-1,-1\n8,5,3,6,12,11,-1,-1,-1,-1\n"
        expected = b"4,1,20,30,4,7,-1,-1,-1,-1\r\n8,6,3,6,12,11,-1,-1,-1,-1\r\n"
        self.assertEqual(prepare_cvmht.convert_annotation(data), expected)
        self.assertEqual(parse_args(["prepare-cvmht"]).command, "prepare-cvmht")

    def test_cli_keeps_annotations_under_dataset_with_default_and_custom_archive(self):
        with TemporaryDirectory() as tmp, patch.object(prepare_cvmht, "prepare_annotations") as prepare:
            project = Path(tmp).resolve()
            dataset = project / "Data" / "CVMHT_AAAI20"
            args = ["prepare-cvmht", "--project-root", str(project)]
            self.assertEqual(main(args), 0)
            prepare.assert_called_once_with(dataset / "GT_txt.zip", dataset / "annotations")
            custom = project / "other.zip"
            self.assertEqual(main(args + ["--archive", str(custom)]), 0)
            prepare.assert_called_with(custom, dataset / "annotations")

    def test_validates_every_file_before_writing_and_preserves_existing_labels(self):
        raw = b"1,0,1,2,3,4,-1,-1,-1,-1\n"
        expected = b"1,1,1,2,3,4,-1,-1,-1,-1\r\n"
        stream = dict(original_annotation_sha256=hashlib.sha256(raw).hexdigest(),
                      annotation_sha256=hashlib.sha256(expected).hexdigest())
        spec = dict(groups=[dict(name="scene", streams={"top": stream, "hor": stream})])
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            manifest = root / "manifests" / "split.json"
            manifest.parent.mkdir()
            manifest.write_text(json.dumps(spec), encoding="utf8")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            archive = root / "GT_txt.zip"
            output = root / "annotations"
            with ZipFile(archive, "w") as z:
                for view in ("top", "hor"):
                    z.writestr(f"GT_txt/scene_{view}.txt", raw)
            with patch.multiple(prepare_cvmht, CONFIGS=root, MANIFESTS={"cvmht": (manifest.name, digest)}):
                output.mkdir()
                conflict = output / "scene_hor.txt"
                conflict.write_bytes(b"user labels")
                with self.assertRaises(FileExistsError):
                    prepare_cvmht.prepare_annotations(archive, output)
                self.assertEqual(conflict.read_bytes(), b"user labels")
                self.assertFalse((output / "scene_top.txt").exists())
                fresh = root / "fresh"
                prepare_cvmht.prepare_annotations(archive, fresh)
                prepare_cvmht.prepare_annotations(archive, fresh)
                self.assertEqual([p.read_bytes() for p in fresh.iterdir()], [expected, expected])
