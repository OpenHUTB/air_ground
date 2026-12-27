"""Reproduce the paper's CVMHT annotations from the authors' GT_txt.zip."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from ag_star.paths import CONFIGS
from ag_star.protocol import MANIFESTS


def convert_annotation(source):
    """Keep the frame numbers and boxes and make the official IDs one-based."""
    rows = []
    for line in source.splitlines():
        if not line.strip():
            continue
        fields = line.split(b",")
        fields[1] = str(int(fields[1]) + 1).encode("ascii")
        rows.append(b",".join(fields) + b"\r\n")
    return b"".join(rows)


def prepare_annotations(archive, directory):
    """Validate all inputs and existing outputs before creating missing files."""
    filename, checksum = MANIFESTS["cvmht"]
    manifest = (CONFIGS / "manifests" / filename).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != checksum:
        raise ValueError("CVMHT split manifest checksum mismatch")
    groups = json.loads(manifest)["groups"]
    pending = {}
    total = 0
    if not Path(archive).is_file():
        raise FileNotFoundError(f"Download GT_txt.zip from the official CVMHAT project to {archive} (see README.md)")
    with ZipFile(archive) as source:
        for group in groups:
            for camera, stream in group["streams"].items():
                name = f"{group['name']}_{camera}.txt"
                entry = source.getinfo("GT_txt/" + name)
                if entry.file_size > 1024 * 1024:
                    raise ValueError(f"Unexpected CVMHT annotation size: {name}")
                raw = source.read(entry)
                if hashlib.sha256(raw).hexdigest() != stream["original_annotation_sha256"]:
                    raise ValueError(f"Unexpected official annotation: {name}")
                data = convert_annotation(raw)
                if hashlib.sha256(data).hexdigest() != stream["annotation_sha256"]:
                    raise ValueError(f"Converted annotation failed verification: {name}")
                total += 1
                output = Path(directory) / name
                if output.exists():
                    if output.read_bytes() != data:
                        raise FileExistsError(f"Refusing to overwrite different annotations: {output}")
                else:
                    pending[output] = data
    Path(directory).mkdir(parents=True, exist_ok=True)
    for path, data in pending.items():
        with path.open("xb") as output:
            output.write(data)
    print(f"CVMHT: verified {total} annotations, wrote {len(pending)} new files.")
