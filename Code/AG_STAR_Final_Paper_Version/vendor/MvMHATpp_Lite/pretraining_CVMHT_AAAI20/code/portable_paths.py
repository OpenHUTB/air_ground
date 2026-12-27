"""Resolve the uploaded fixed split on a new machine without rewriting its protocol."""
import os
from pathlib import Path, PureWindowsPath



def resolve_image_directory(dataset_root, tail, group_name):
    """Accept the same group's flat or double-folder extraction layout."""
    candidates = [dataset_root.joinpath(*tail)]
    if tail == (group_name, 'frame_sel', tail[-1]):
        candidates.append(dataset_root/group_name/group_name/'frame_sel'/tail[-1])
    elif tail == (group_name, group_name, 'frame_sel', tail[-1]):
        candidates.append(dataset_root/group_name/'frame_sel'/tail[-1])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError('Uploaded image directory missing; checked: ' +
                            ', '.join(str(path) for path in candidates))


def relocate_split_paths(manifest, root, base):
    root, base = Path(root), Path(base)
    repository = next(parent for parent in Path(__file__).resolve().parents
                     if (parent / "Code" / "AG_STAR_Final_Paper_Version").is_dir())
    dataset_root = Path(os.environ.get('CVMHT_DATA_ROOT', str(repository / "Data/CVMHT_AAAI20")))
    for group in manifest['groups']:
        for stream in group['streams'].values():
            annotation = Path(stream['annotation'])
            name = PureWindowsPath(str(stream['annotation'])).name
            local_annotation = dataset_root.parent / 'annotations' / name
            if not local_annotation.is_file():
                local_annotation = root / 'data/annotations' / name
            if local_annotation.is_file():
                annotation = local_annotation
                stream['annotation'] = str(annotation)
            elif not annotation.is_file():
                raise FileNotFoundError('Uploaded annotation missing: ' + str(local_annotation))
            directory = Path(stream['image_directory'])
            if os.environ.get('CVMHT_DATA_ROOT') or not directory.is_dir():
                parts = PureWindowsPath(str(stream['image_directory'])).parts
                if 'CVMHT_AAAI20' not in parts:
                    raise FileNotFoundError('Image path has no CVMHT_AAAI20 root: ' + str(directory))
                tail = parts[parts.index('CVMHT_AAAI20') + 1:]
                if not tail or any(part in ['..', '.'] for part in tail):
                    raise ValueError('Invalid relative image directory: ' + str(directory))
                directory = resolve_image_directory(dataset_root, tail, group['name'])
                stream['image_directory'] = str(directory)
                stream['first'] = str(directory / '0001.jpg')
                stream['last'] = str(directory / ('%04d.jpg' % group['frames']))
    return manifest
