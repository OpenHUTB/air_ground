"""Create the exact user-authorized 10-group train / 5-group test split, without moving images."""
from collections import defaultdict
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'code'))
from common import BASE, ROOT, load_split, read, save_json, sha
from ag_star.paths import PROJECT_ROOT, dataset_root

HELD_OUT = {
    'canteen': 'V0-S_canteen_1-G_3',
    '55': 'V1-S_55-G_2',
    'library': 'V1-S_library-G_3',
    'square': 'V1-S_square-G_3',
    'playground': 'V2-S_playground_2-G_3',
}


def scene_of(name):
    for scene in HELD_OUT:
        if f'-S_{scene}' in name:
            return scene
    raise ValueError(name)


def main():
    current = ROOT/'data/dataset_split.json'
    if current.exists():
        checked = load_split()
        assert checked['test'] == list(HELD_OUT.values())
        assert checked['train'] == [g['name'] for g in checked['groups'] if g['name'] not in checked['test']]
        print('Existing fixed split verified:', current)
        return
    annotation_dir = dataset_root(PROJECT_ROOT, 'CVMHT_AAAI20') / 'annotations'
    source_root = BASE/'experiment_results/CVMHT_AAAI20_ablation'
    manifest = read(source_root/'dataset_split.json')
    catalog = read(source_root/'data_adapter/image_hashes.json')
    fingerprints = {r['path']: r for r in catalog}
    groups = copy.deepcopy(manifest['groups'])
    test = list(HELD_OUT.values())
    train = [g['name'] for g in groups if g['name'] not in test]
    assert len(groups) == 15 and len(train) == 10 and len(test) == 5
    hashes = {'train': defaultdict(list), 'test': defaultdict(list)}
    for g in groups:
        split = 'test' if g['name'] in test else 'train'
        g['split'] = split
        g['scene'] = scene_of(g['name'])
        for camera, stream in g['streams'].items():
            local = annotation_dir / f"{g['name']}_{camera}.txt"
            if not local.is_file() or sha(local) != stream['annotation_sha256']:
                raise ValueError(f'Check {local} or run python run.py prepare-cvmht first.')
            stream['annotation'] = local.relative_to(PROJECT_ROOT).as_posix()
            image_dir = Path(stream['image_directory'])
            actual = sorted(int(p.stem) for p in image_dir.glob('*.jpg'))
            assert actual == list(range(1, g['frames']+1))
            for f in actual:
                p = image_dir/f'{f:04d}.jpg'
                entry = fingerprints[str(p)]
                assert p.stat().st_size == entry['bytes'] and entry['shape'] is not None
                hashes[split][entry['sha256']].append({'group': g['name'], 'camera': camera, 'frame': f})
    shared = sorted(set(hashes['train']) & set(hashes['test']))
    overlaps = []
    windows = set()
    for digest in shared:
        left, right = hashes['train'][digest], hashes['test'][digest]
        windows.update((r['group'], r['frame']) for r in left)
        overlaps.append({'sha256': digest, 'train': left, 'test': right})
    result = {'dataset': 'CVMHT_AAAI20', 'official_split': False, 'seed': 42,
              'train': train, 'test': test, 'validation': [], 'held_out_by_scene': HELD_OUT,
              'groups': groups, 'camera_order': ['top', 'hor'],
              'identity_mapping': 'canonical_id=official_id+1, applied identically to both cameras',
              'shared_image_policy': 'retain_all_training_frames_as_explicitly_requested',
              'training_synchronized_frames': sum(g['frames'] for g in groups if g['split']=='train'),
              'test_synchronized_frames': sum(g['frames'] for g in groups if g['split']=='test'),
              'shared_image_hashes': len(shared), 'affected_train_synchronized_windows': len(windows),
              'limitations': ['User explicitly retained shared train/test images. This is not a leakage-free holdout or unseen-scene generalization test.',
                             'All five scenes appear in both train and test; no separate validation set was requested.',
                             'These video pairs have previously been inspected/evaluated. This is a new training protocol, not the previous all-15 external test.'],
              'source_manifest_sha256': sha(source_root/'dataset_split.json'),
              'source_full_image_audit_sha256': sha(source_root/'data_adapter/image_hashes.json')}
    save_json(ROOT/'data/shared_images.json', {'affected_train_windows': len(windows), 'shared': overlaps})
    save_json(current, result)
    summary = ['# 固定数据划分', '', '按用户要求，每个场景留一组测试，其余十组全部训练，不剔除共享图像或同步窗口。', '',
               '| 场景 | 训练组 | 测试组 |', '|---|---|---|']
    for scene, held in HELD_OUT.items():
        summary.append(f"| {scene} | {', '.join(g['name'] for g in groups if g['scene']==scene and g['split']=='train')} | {held} |")
    summary += ['', f"训练：10 组、{result['training_synchronized_frames']} 个同步帧位置、16800 张图像；测试：5 组、{result['test_synchronized_frames']} 个同步帧位置、6600 张图像。",
                f'训练测试精确共享 {len(shared)} 个图像 SHA256，影响 {len(windows)} 个训练同步窗口，已按用户明确要求保留。不能将这种划分称为无图像重合的泛化测试。',
                '没有另取验证集，不按测试集选择最佳轮次，训练默认保存最终轮权重。原始数据、旧权重和旧Experiment_Results不作修改。',
                '图像路径沿用本地 frame_sel；标注位于 Data/CVMHT_AAAI20/annotations，连续局部帧号为 1..N。',
                '预训练、微调的数据加载器仅索引 train 清单，test 不作为额外训练样本；图像内容共享问题已在上面单独记录。']
    (ROOT/'dataset_split.md').write_text('\n'.join(summary)+'\n', encoding='utf-8')
    print('Prepared:', current)
    print('Train: 10 groups, 8400 synchronized frames. Test: 5 groups, 3300 synchronized frames.')
    print('Shared-image train windows retained by user request:', len(windows))


if __name__ == '__main__':
    main()
