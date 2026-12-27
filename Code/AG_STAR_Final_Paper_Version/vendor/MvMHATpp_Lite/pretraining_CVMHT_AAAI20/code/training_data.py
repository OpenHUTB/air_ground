from collections import defaultdict, OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def annotations(path):
    result = defaultdict(list)
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            f, identity, x, y, w, h, *_ = map(float, line.split(','))
            if w <= 0 or h <= 0:
                raise ValueError(f'Invalid box in {path}: {line}')
            result[int(f)].append((int(identity), x, y, w, h))
    return result


def training_groups(manifest):
    groups = [g for g in manifest['groups'] if g['name'] in manifest['train']]
    if len(groups) != 10 or any(g['name'] in manifest['test'] for g in groups):
        raise ValueError('Training loader may index only the fixed ten training groups.')
    return groups


class ImageCache:
    def __init__(self):
        self.cache = OrderedDict()

    def image(self, path):
        key = str(path)
        if key not in self.cache:
            value = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if value is None:
                raise ValueError('Unreadable image: '+key)
            self.cache[key] = value
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


def crop(image, row):
    _, x, y, w, h = row
    height, width = image.shape[:2]
    left, top = max(0, int(x)), max(0, int(y))
    right, bottom = min(width, int(x+w)), min(height, int(y+h))
    if right <= left or bottom <= top:
        return None
    return image[top:bottom, left:right, ::-1].copy()


class PersonCrops(Dataset):
    def __init__(self, manifest, config):
        self.groups = [g['name'] for g in training_groups(manifest)]
        self.images, self.samples = [], []
        self.cache = ImageCache()
        stride = int(config['frame_stride'])
        if stride < 1:
            raise ValueError('frame_stride must be positive')
        for group in training_groups(manifest):
            for camera in ['top', 'hor']:
                stream = group['streams'][camera]
                rows = annotations(stream['annotation'])
                for frame in range(1, group['frames']+1, stride):
                    index = len(self.images)
                    self.images.append(str(Path(stream['image_directory'])/f'{frame:04d}.jpg'))
                    for row in rows.get(frame, []):
                        self.samples.append((index, row))
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(.5, 1.), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(),
            transforms.Normalize(config['mean'], config['std']),
        ])
        if not self.samples:
            raise ValueError('No training crops')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_index, row = self.samples[index]
        array = crop(self.cache.image(self.images[image_index]), row)
        if array is None:
            raise ValueError(f'Box has no visible pixels: {self.images[image_index]} {row}')
        return self.transform(Image.fromarray(array))


class SynchronizedPairs(Dataset):
    def __init__(self, manifest):
        self.groups = training_groups(manifest)
        self.cache = ImageCache()
        self.rows = {(g['name'], c): annotations(g['streams'][c]['annotation'])
                     for g in self.groups for c in ['top', 'hor']}
        # Same camera/time ordering as the original Lite adjacent-frame trainer.
        self.indices = [(i, f) for i, g in enumerate(self.groups)
                        for f in range(1, g['frames'], 2)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        group_index, first = self.indices[index]
        group = self.groups[group_index]
        crops, sizes = [], []
        for camera in ['top', 'hor']:
            directory = Path(group['streams'][camera]['image_directory'])
            for frame in [first, first+1]:
                image = self.cache.image(directory/f'{frame:04d}.jpg')
                current = []
                for row in self.rows[group['name'], camera].get(frame, []):
                    array = crop(image, row)
                    if array is not None:
                        current.append(cv2.resize(array, (224, 224)).transpose(2, 0, 1))
                if current:
                    sizes.append(len(current))
                    crops.extend(current)
        if len(sizes) < 2:
            raise ValueError(f'Insufficient views/times for training: {group["name"]} {first}')
        return group['name'], first, sizes, np.stack(crops)


def keep_window(value):
    return value
