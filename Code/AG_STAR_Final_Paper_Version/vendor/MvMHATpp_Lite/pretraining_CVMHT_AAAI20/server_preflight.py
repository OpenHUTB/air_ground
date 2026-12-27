"""Python 3.6+ launcher: check the uploaded Lite pretrainer on an allocated school GPU.

No optimizer updates, weight downloads, formal training, or checkpoint changes.
The installed private Python 3.10 executes the actual pretraining check.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent

ENVIRONMENT_CHECK = r'''
import json, sys
from importlib import metadata
import torch, torchvision, timm, cv2, numpy
assert sys.version_info[:2] == (3, 10), sys.version
assert metadata.version('torch') == '2.0.0+metax2.24.0.5', metadata.version('torch')
assert metadata.version('torchvision') == '0.15.1+metax2.24.0.5', metadata.version('torchvision')
assert torch.cuda.is_available(), 'Allocated MetaX GPU is not usable. Check allocation, device mounts and MACA runtime libraries.'
x = torch.ones(2, device='cuda')
assert float(x.sum()) == 2
torch.cuda.synchronize()
result = {'python': sys.executable, 'torch': metadata.version('torch'),
          'torchvision': metadata.version('torchvision'), 'timm': timm.__version__,
          'device': torch.cuda.get_device_name(0), 'gpu_visible_count': torch.cuda.device_count()}
with open(sys.argv[1], 'w') as out: json.dump(result, out, indent=2)
print('GPU_IMPORT_OK', json.dumps(result), flush=True)
'''

DATA_CHECK = r'''
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root/'code'))
from common import load_split
manifest = load_split()
images = 0
for group in manifest['groups']:
    for camera, stream in group['streams'].items():
        directory = Path(stream['image_directory'])
        expected = {'%04d.jpg' % f for f in range(1, group['frames']+1)}
        actual = {p.name for p in directory.glob('*.jpg')}
        if actual != expected:
            raise ValueError('Image sequence mismatch in %s: missing=%s extra=%s' %
                             (directory, sorted(expected-actual)[:10], sorted(actual-expected)[:10]))
        if any((directory/name).stat().st_size == 0 for name in expected):
            raise ValueError('Empty image in ' + str(directory))
        images += len(expected)
result = {'train_groups': manifest['train'], 'test_groups': manifest['test'],
          'checked_image_files': images, 'annotation_hashes_verified': True,
          'protocol_file_rewritten': False, 'decoded_all_images': False,
          'shared_image_policy': manifest['shared_image_policy']}
with open(sys.argv[2], 'w') as out: json.dump(result, out, indent=2)
print('DATA_PATHS_OK: train=10 test=5 images=%d' % images, flush=True)
'''


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, default=BASE/'lite_metax_env')
    parser.add_argument('--maca-root', type=Path, help='School-provided MACA SDK directory, if needed')
    args = parser.parse_args()
    runtime = args.runtime_dir.resolve()
    python = runtime/'env/bin/python'
    if not python.is_file():
        raise FileNotFoundError('Private Python missing: ' + str(python))
    if not (ROOT/'code/portable_paths.py').is_file():
        raise FileNotFoundError('Upload the updated pretraining folder, including code/portable_paths.py.')
    out = ROOT/'checks'/('server_%s_%s' % (time.strftime('%Y%m%d_%H%M%S'), os.getpid()))
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    configured = args.maca_root or (Path(env['MACA_PATH']) if env.get('MACA_PATH') else None)
    if configured is None:
        owner = runtime/'owner.json'
        if owner.is_file():
            candidate = Path(json.loads(owner.read_text(encoding='utf-8'))['maca_root'])
            if candidate.is_dir():configured = candidate
    report = {'status': 'running', 'training_started': False, 'optimizer_updates': 0,
              'formal_checkpoint_created': False, 'runtime_dir': str(runtime),
              'maca_root': str(configured) if configured else None,
              'target': 'School MetaX C550; earlier MX-SMI reported MACA 3.9.1.6 / driver 3.10.33',
              'compatibility': 'Must be established by real imports and actual MAE GPU forward/backward.'}
    log = (out/'preflight.log').open('w', encoding='utf-8')

    def emit(value):
        print(value, flush=True)
        log.write(str(value)+'\n');log.flush()

    def check(stage, command):
        report['stage'] = stage
        write_json(out/'status.json', report)
        emit('\nCHECK: '+stage)
        process = subprocess.Popen([str(x) for x in command], cwd=str(BASE), env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                emit(line.rstrip('\n'))
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill();process.wait()
            raise
        if code:raise RuntimeError('%s failed (exit %s). See %s' % (stage, code, out/'preflight.log'))

    try:
        emit('Results: '+str(out))
        emit('Run this check in a scheduler job allocated one MetaX GPU.')
        if configured is not None:
            configured = configured.resolve()
            if not configured.is_dir():raise FileNotFoundError('MACA SDK path missing: '+str(configured))
            env['MACA_PATH'] = str(configured)
            env['MACA_CLANG_PATH'] = str(configured/'mxgpu_llvm/bin')
            libraries = [str(configured/p) for p in ['lib', 'mxgpu_llvm/lib', 'ompi/lib'] if (configured/p).is_dir()]
            env['LD_LIBRARY_PATH'] = ':'.join(libraries+[env.get('LD_LIBRARY_PATH', '')]).rstrip(':')
            env['PATH'] = str(configured/'bin')+':'+str(configured/'mxgpu_llvm/bin')+':'+env.get('PATH', '')
            emit('MACA SDK: '+str(configured))
        else:
            emit('MACA SDK path not found; checking whether system library paths already supply the runtime.')
        check('framework_import_and_allocated_GPU', [python, '-u', '-c', ENVIRONMENT_CHECK, out/'environment.json'])
        check('fixed_split_and_uploaded_files', [python, '-u', '-c', DATA_CHECK, ROOT, out/'dataset.json'])
        check('actual_MAE_GPU_forward_backward', [python, '-u', ROOT/'pretrain.py', '--check', '--device', 'cuda',
                                                '--check-output', out/'model_check.json'])
        model = json.loads((out/'model_check.json').read_text(encoding='utf-8'))
        if (model['device'] != 'cuda' or model['optimizer_updates'] != 0 or model['formal_checkpoint_created']
                or model['test_groups_indexed']):
            raise RuntimeError('Unexpected pretraining-check result; refusing to report success.')
        report.update(status='passed', gpu_check_passed=True, data_check_passed=True,
                      actual_pretrainer_check_passed=True, checked_batch_size=model['checked_batch_size'],
                      amp=model['amp'],
                      limitations=['Two real training crops only; full epoch, default batch-16 memory, '
                                   'multiprocess loading, AdamW updates and checkpoint I/O were not tested.'])
        write_json(out/'status.json', report)
        emit('\nPREFLIGHT_PASSED: actual MAE loss/backward passed on the allocated GPU; no optimizer update or checkpoint.')
        emit('Full-training capacity and stability still require monitoring after formal launch.')
        return report
    except BaseException:
        report.update(status='failed', error=traceback.format_exc())
        write_json(out/'status.json', report)
        emit(report['error'])
        emit('PREFLIGHT_FAILED: do not start a full training run until the failure is resolved.')
        raise
    finally:
        log.close()


if __name__ == '__main__':
    main()
