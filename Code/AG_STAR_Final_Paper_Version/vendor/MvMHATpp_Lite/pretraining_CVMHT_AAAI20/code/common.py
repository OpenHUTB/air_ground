import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from portable_paths import relocate_split_paths

ROOT = Path(__file__).resolve().parents[1]
LITE = ROOT.parent
BASE = LITE.parent
sys.path.insert(0, str(BASE.parent))
from ag_star.paths import baseline_cvmht_outputs, published_artifact

OUTPUTS = baseline_cvmht_outputs("Server")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def save_torch(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, pending)
    pending.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def worker_init(_):
    import cv2
    cv2.setNumThreads(0)
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def source_hashes():
    return {str(p.relative_to(ROOT)): sha(p) for folder in [ROOT, ROOT/'code']
            for p in folder.glob('*.py')}


def training_signature(stage, cfg):
    return {'stage': stage, 'config': cfg, 'split_sha256': sha(ROOT/'data/dataset_split.json'),
            'code_sha256': source_hashes(),
            'loss_sha256': {n: sha(LITE/n) for n in ['losses/objective.py', 'losses/official.py',
                                                    'association/matrix.py', 'models/stan_fc.py', 'config.py']}}


def output_directory(stage, resume):
    if resume:
        path = Path(resume).resolve()
        if not any(folder.resolve() in path.parents for folder in (OUTPUTS, ROOT/'outputs')):
            raise ValueError(f'Resume checkpoint must be inside {OUTPUTS} or the historical outputs directory.')
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.parent
    out = OUTPUTS/f'{stage}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    out.mkdir(parents=True, exist_ok=False)
    return out


def saved_checkpoint(pointer, key):
    return published_artifact(OUTPUTS, pointer, key, ROOT/'outputs')


def cosine_lr(progress, epochs, peak, minimum, warmup=0):
    if warmup > 0 and progress < warmup:
        return peak * max(progress / warmup, 0.001)
    fraction = min(1., max(0., (progress-warmup)/max(epochs-warmup, 1)))
    return minimum + .5*(peak-minimum)*(1+math.cos(math.pi*fraction))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load_split():
    path = ROOT/'data/dataset_split.json'
    if not path.exists():
        raise FileNotFoundError('Run prepare_data.py first; pretrain.py does this automatically if the split is missing.')
    manifest = relocate_split_paths(read(path), ROOT, BASE)
    assert len(manifest['train']) == 10 and len(manifest['test']) == 5
    assert not set(manifest['train']) & set(manifest['test'])
    assert manifest['shared_image_policy'] == 'retain_all_training_frames_as_explicitly_requested'
    for group in manifest['groups']:
        for stream in group['streams'].values():
            if sha(stream['annotation']) != stream['annotation_sha256']:
                raise ValueError('Annotation changed: '+stream['annotation'])
    return manifest


def environment(device):
    import cv2
    import timm
    return {'python': sys.version, 'executable': sys.executable, 'torch': torch.__version__,
            'timm': timm.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__,
            'cuda': torch.version.cuda, 'device': str(device),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
