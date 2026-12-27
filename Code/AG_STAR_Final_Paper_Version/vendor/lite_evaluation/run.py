"""Evaluate the final self-pretrained Lite on its fixed five test groups only."""
import argparse
from collections import defaultdict
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE = Path(__file__).resolve().parent
SERVER = HERE.parent
TRAINING = SERVER/'MvMHATpp_Lite/pretraining_CVMHT_AAAI20'
sys.path.insert(0, str(SERVER.parent))
from ag_star.paths import latest_baseline_finetune
sys.path.insert(0, str(SERVER))

sys.path.insert(0, str(HERE/'core'))

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import config
from models.stan_fc import STAN_FC
from datasets.windows import read_rows
from tracking.multicamera import MultiCameraTracker
from evaluation.full_metrics import FullMetrics
from evaluation.metrics import PAPER_COLUMNS


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def save(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for stream in self.streams: stream.write(s); stream.flush()
    def flush(self):
        for stream in self.streams: stream.flush()


class LiteForEvaluation(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.vit = timm.create_model('vit_small_patch16_224.augreg_in1k', pretrained=False)
        self.stan = STAN_FC()
    def forward(self, images):
        return F.normalize(self.backbone.vit.forward_features(images)[:,0], dim=-1)


def load_manifest():
    # Relocate paths using the same helper as this training run, without importing
    # the training engine, running preflight backward, or touching its signatures.
    import importlib.util
    path = TRAINING/'code/portable_paths.py'
    spec = importlib.util.spec_from_file_location('evaluation_portable_paths', path)
    portable = importlib.util.module_from_spec(spec); spec.loader.exec_module(portable)
    manifest = portable.relocate_split_paths(read(TRAINING/'data/dataset_split.json'), TRAINING, SERVER)
    if len(manifest['test']) != 5 or len(manifest['train']) != 10:
        raise ValueError('Expected the unchanged custom 10/5 split.')
    if set(manifest['test']) & set(manifest['train']): raise ValueError('Overlapping group names')
    groups = [next(g for g in manifest['groups'] if g['name']==name) for name in manifest['test']]
    if sum(g['frames'] for g in groups) != 3300: raise ValueError('Expected 3300 synchronized test frames')
    for group in groups:
        if list(group['streams']) != ['top','hor']: raise ValueError('Camera order must be top, hor')
        for stream in group['streams'].values():
            if sha(stream['annotation']) != stream['annotation_sha256']: raise ValueError('Annotation hash mismatch')
    return manifest, groups


class TestGroup(Dataset):
    def __init__(self, group, limit=None, include_ids=False):
        self.include_ids = include_ids
        self.scene = group['name']
        self.paths = {c:Path(s['image_directory']) for c,s in group['streams'].items()}
        self.gt = {c:read_rows(Path(s['annotation'])) for c,s in group['streams'].items()}
        self.frames = list(range(1, min(group['frames'], limit or group['frames'])+1))
    def __len__(self): return len(self.frames)
    def __getitem__(self,index):
        frame = self.frames[index]; groups = []
        for camera, directory in self.paths.items():
            p = directory/f'{frame:04d}.jpg'
            image = cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None: raise ValueError('Unreadable image: '+str(p))
            h,w = image.shape[:2]; boxes = []; crops = []; ids = []
            for row in self.gt[camera].get(frame,[]):
                _,x,y,bw,bh,*_ = row
                left,top = max(0,int(x)),max(0,int(y))
                right,bottom = min(w,int(x+bw)),min(h,int(y+bh))
                if right<=left or bottom<=top: continue
                if self.include_ids: ids.append(int(row[0]))
                crop = cv2.resize(image[top:bottom,left:right],(224,224))
                crops.append(crop[:,:,::-1].transpose(2,0,1)); boxes.append([x,y,bw,bh])
            groups.append((camera,boxes,np.stack(crops) if crops else np.empty((0,3,224,224),np.uint8)))
            if self.include_ids: groups[-1] += (ids,)
        return frame,groups


def keep(x): return x
def worker_init(_): cv2.setNumThreads(0)


def verify_checkpoint(checkpoint, smoke):
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    signature = state.get('signature',{})
    if state.get('stage') != 'lite_finetuning': raise ValueError('Expected complete fine-tuned Lite, not MAE backbone.')
    if signature.get('split_sha256') != sha(TRAINING/'data/dataset_split.json'):
        raise ValueError('Checkpoint and test split differ.')
    cfg = signature['config']
    if not smoke and state['epoch'] != cfg['epochs']:
        raise ValueError('Formal evaluation requires the final completed epoch; no test-based epoch selection.')
    if state.get('optimizer_steps',0) < 1: raise ValueError('No recorded optimizer updates')
    status_path = checkpoint.parent/'status.json'
    if not smoke and (not status_path.is_file() or read(status_path).get('state') != 'complete'):
        raise ValueError('Training status is not complete; wait for fine-tuning to finish.')
    for rel, digest in signature.get('loss_sha256',{}).items():
        if sha(TRAINING.parent/rel) != digest: raise ValueError('Training dependency changed: '+rel)
    return state,cfg


def write_report(out, result, provenance):
    columns = list(PAPER_COLUMNS)+['IDSW','FP','FN','Frag','AssA','DetA']
    rows = [('overall',result['combined'])]+list(result['by_scene'].items())
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f); writer.writerow(['group']+columns)
        for name,values in rows: writer.writerow([name]+[values[k] for k in columns])
    counts = {'IDSW','FP','FN','Frag'}
    lines = ['# Lite 自有预训练与微调后的测试结果','',
             '仅针对固定5组自定义测试划分；训练与测试存在已披露的共享图像，不称为无重叠泛化结果。',
             '输入为真实标注框；不使用ViSA、DDM；不与旧15组全量测试或MvMHAT结果直接比较。','',
             '实验组：'+provenance.get('variant','E0'),
             '权重：`'+provenance['checkpoint']+'`',
             '完成轮次：'+str(provenance['epoch']),
             'Smoke诊断：'+str(provenance['smoke']),'',
             '| 指标 | 总体结果 |','|---|---:|']
    for key in columns:
        value=result['combined'][key]
        lines.append('| '+key+' | '+(str(int(value)) if key in counts else f'{value*100:.4f}%')+' |')
    lines += ['','| 测试组 | IDF1 | HOTA | AIDF1 | MHAA | IDSW |','|---|---:|---:|---:|---:|---:|']
    for name,values in result['by_scene'].items():
        lines.append('| '+name+' | '+' | '.join([f'{values[k]*100:.4f}%' for k in ['IDF1','HOTA','AIDF1','MHAA']]+[str(values['IDSW'])])+' |')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1); cv2.setNumThreads(0)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Allocated GPU unavailable')
    if device.type=='cuda':
        torch.cuda.manual_seed_all(42); torch.backends.cuda.matmul.allow_tf32=False
    checkpoint=args.checkpoint.resolve()
    if not checkpoint.is_file(): raise FileNotFoundError('Checkpoint missing: '+str(checkpoint))
    manifest, groups=load_manifest()
    state,cfg=verify_checkpoint(checkpoint,args.smoke)
    model=LiteForEvaluation()
    model.load_state_dict(state['model'],strict=True)
    model.requires_grad_(False).to(device).eval()
    checkpoint_hash=sha(checkpoint)
    out=checkpoint.parent/('evaluation_smoke_' if args.smoke else 'evaluation_test_')
    out=Path(str(out)+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
    if getattr(args, 'result_dir', None): out = args.result_dir
    out.mkdir(exist_ok=False)
    provenance={'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,'epoch':state['epoch'],
                'test_groups':manifest['test'],'test_split_sha256':sha(TRAINING/'data/dataset_split.json'),
                'smoke':args.smoke,'training_performed':False,'device':str(device),'seed':42,
                'detections':'gt_boxes','camera_order':['top','hor'],'normalization':{'mean':cfg['mean'],'std':cfg['std']},
                'shared_image_policy':manifest['shared_image_policy'],'official_split':False,
                'test_selected_weights':False,'code_sha256':{str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*.py')},
                'tracking':{k:getattr(config,k) for k in ['RENEW_TIME','inference_mode','inference_time_assign_type','inference_global_threshold']}}
    head = getattr(args, 'head', None)
    variant = getattr(args, 'variant', 'E0')
    provenance.update(variant=variant, head_parameters=sum(p.numel() for p in head.parameters()) if head else 0,
                      base_parameters=sum(p.numel() for p in model.parameters()))
    from cseac_tracking import FrameCalibration
    from cseac_metrics import CandidateMetrics, PairedCandidateMetrics
    from cseac import color_evidence, extract
    extract_v2 = getattr(args, 'evidence_extractor', None)
    if extract_v2 is not None:
        extract = extract_v2
    diagnostics = (PairedCandidateMetrics(config.inference_global_threshold)
                   if extract_v2 is not None else CandidateMetrics())
    save(out/'configuration.json',provenance)
    save(out/'environment.json',{'python':sys.version,'torch':torch.__version__,'timm':timm.__version__,
                                'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None})
    print('RESULT_DIRECTORY',out,flush=True)
    with (out/'evaluation.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            metrics=FullMetrics(); total_frames=0; start=time.perf_counter(); runtime=[]
            mean=torch.tensor(cfg['mean'],device=device).view(1,3,1,1)
            std=torch.tensor(cfg['std'],device=device).view(1,3,1,1)
            chosen=groups[:1] if args.smoke else groups
            for g in chosen:
                data=TestGroup(g,args.smoke_frames if args.smoke else None, include_ids=True)
                tracker=MultiCameraTracker(data.paths,model.stan,384,device)
                hook = FrameCalibration(head, variant == 'E7', paired_diagnostics=extract_v2 is not None)
                tracker.updater.cross_view_hook = hook
                folder=out/'predictions';folder.mkdir(exist_ok=True)
                predictions={c:defaultdict(list) for c in data.paths}
                seconds=0.; group_start=time.perf_counter()
                loader=DataLoader(data,batch_size=None,num_workers=args.workers,collate_fn=keep,worker_init_fn=worker_init)
                for i,(frame,observations) in enumerate(loader):
                    if device.type=='cuda': torch.cuda.synchronize()
                    t=time.perf_counter()
                    crops=[o[2] for o in observations if len(o[2])]
                    evidence = None
                    if crops:
                        images=torch.as_tensor(np.concatenate(crops),device=device).float()/255
                        if head is None:
                            embeddings=torch.cat([model((part-mean)/std) for part in images.split(args.crop_batch)]).cpu().numpy()
                        else:
                            heights = images.new_tensor([box[3] for o in observations for box in o[1]])
                            result = [extract(model.backbone.vit, x,h,mean,std) for x,h in
                                      zip(images.split(args.crop_batch), heights.split(args.crop_batch))]
                            embeddings = torch.cat([r[0] for r in result]).cpu().numpy()
                            evidence = torch.cat([r[1] for r in result]).split([len(o[1]) for o in observations])
                    else: embeddings=np.empty((0,384),np.float32)
                    if not np.isfinite(embeddings).all(): raise FloatingPointError('Nonfinite features')
                    hook.bind(evidence)
                    rows=tracker.step(frame,{o[0]:o[1] for o in observations},embeddings)
                    if device.type=='cuda': torch.cuda.synchronize()
                    seconds+=time.perf_counter()-t
                    last = hook.last
                    if head is None and last is not None:
                        heights = images.new_tensor([box[3] for o in observations for box in o[1]])
                        rel = color_evidence(images, heights)[2].split([len(o[1]) for o in observations])
                        order, score, _ = last
                        weak = (rel[0][order[0]][:,None] * rel[1][order[1]][None,:]).mean(-1)
                        last = order, score, weak.cpu().numpy()
                    if extract_v2 is None:
                        diagnostics.update(last,observations)
                    else:
                        diagnostics.update(last,hook.raw_scores,observations)
                    for camera,rs in rows.items():
                        for fr,pid,*box in rs: predictions[camera][fr].append([pid,*box])
                    if (i+1)%100==0: print(data.scene,i+1,'/',len(data),flush=True)
                for camera,frames in predictions.items():
                    with (folder/f'{data.scene}_{camera}.txt').open('w',encoding='utf-8') as f:
                        for frame,rs in sorted(frames.items()):
                            for pid,x,y,w,h in rs:f.write(f'{frame},{pid},{x:.4f},{y:.4f},{w:.4f},{h:.4f},-1,-1,-1,-1\n')
                metrics.add_predictions(data,folder);total_frames+=len(data)
                runtime.append({'group':data.scene,'frames':len(data),'forward_tracking_seconds':seconds,'wall_seconds':time.perf_counter()-group_start})
                save(out/'status.json',{'state':'running','completed_groups':[r['group'] for r in runtime], 'frames':total_frames})
                print('FINISHED_GROUP',data.scene,flush=True)
            result=metrics.finish()
            if not args.smoke and (total_frames!=3300 or len(result['by_scene'])!=5):raise AssertionError('Incomplete test coverage')
            assert sha(checkpoint)==checkpoint_hash
            assert all(torch.equal(v.cpu(),state['model'][k]) for k,v in model.state_dict().items())
            result.update(provenance=provenance,runtime={'groups':runtime,'wall_seconds':time.perf_counter()-start,'synchronized_frames':total_frames},
                          verification={'parameters_unchanged':True,'checkpoint_unchanged':True})
            candidate_results = diagnostics.result()
            if extract_v2 is None:
                result['fc_candidates'] = candidate_results
            else:
                result['fc_candidates'] = candidate_results['calibrated']
                result['fc_paired'] = candidate_results
            result['forward_tracking_fps'] = total_frames / sum(r['forward_tracking_seconds'] for r in runtime)
            save(out/'metrics.json',result);write_report(out,result,provenance)
            save(out/'status.json',{'state':'complete','smoke':args.smoke,'groups':len(chosen),'frames':total_frames})
            print('EVALUATION_COMPLETE',out,flush=True)
            print(json.dumps({k:result['combined'][k] for k in PAPER_COLUMNS},indent=2),flush=True)
        except BaseException:
            save(out/'status.json',{'state':'failed','traceback':traceback.format_exc()});raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--crop-batch',type=int,default=32)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--smoke-frames',type=int,default=35)
    args=parser.parse_args()
    if args.crop_batch<1 or args.workers<0 or args.smoke_frames<1:parser.error('Invalid batch/worker/frame count')
    if args.checkpoint is None:
        args.checkpoint = latest_baseline_finetune(TRAINING/'outputs')
    evaluate(args)


if __name__=='__main__':main()
