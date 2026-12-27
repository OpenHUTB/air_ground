import contextlib
import csv
import math
from pathlib import Path
import sys
import time
import traceback

import cv2
import torch
from torch.utils.data import DataLoader

from common import (ROOT, LITE, Tee, cosine_lr, environment, load_split, output_directory,
                    read, restore_rng, rng_state, save_json, save_torch, saved_checkpoint, seed_all, sha,
                    training_signature, worker_init)
from training_data import PersonCrops, SynchronizedPairs, keep_window
from training_models import ARCH, MaskedPretrainer, TrainableLite


def device_for(args):
    name = args.device or ('cpu' if args.check else 'cuda')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Activate MVMHAT_PP or explicitly choose --device cpu.')
    return torch.device(name)


def loader_for(dataset, epoch, cfg, pairs=False, device=None):
    generator = torch.Generator().manual_seed(int(cfg['seed'])+epoch)
    return DataLoader(dataset, batch_size=None if pairs else int(cfg['batch_size']),
                      collate_fn=keep_window if pairs else None, shuffle=True,
                      num_workers=int(cfg['workers']), worker_init_fn=worker_init,
                      generator=generator, pin_memory=(device.type=='cuda'), drop_last=False)


def restore(resume, model, optimizer, scaler, signature):
    if not resume:
        return 0, 0
    state = torch.load(resume, map_location='cpu', weights_only=False)
    if state['signature'] != signature:
        raise ValueError('Resume configuration, split, or source differs from the saved run.')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    restore_rng(state['rng'])
    return state['epoch'], state['optimizer_steps']


def check_resume_before_writing(resume, signature):
    if resume:
        state = torch.load(resume,map_location='cpu',weights_only=False)
        if state['signature'] != signature:
            raise ValueError('Resume configuration, device, split, or source differs. No existing run files were modified.')


def append_history(out, epoch, loss, lr, samples, updates, seconds):
    path = out/'train.csv'
    fresh = not path.exists()
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if fresh:
            writer.writerow(['epoch','train_loss','learning_rate','samples','optimizer_steps','seconds'])
        writer.writerow([epoch,loss,lr,samples,updates,seconds])


def save_epoch(out, stage, model, optimizer, scaler, signature, epoch, updates, loss, cfg):
    state = {'stage':stage, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
             'scaler':scaler.state_dict(), 'signature':signature, 'epoch':epoch,
             'optimizer_steps':updates, 'rng':rng_state(), 'training_loss':loss}
    if stage in {'lite_finetuning', 'mae_pretraining', 'vit_pretraining'}:
        state.update(held_out_groups_indexed_for_training=False, test_metrics_used_for_selection=False,
                     shared_images_retained_per_user_request=True)
    save_torch(out/'last.pt', state)
    if epoch % int(cfg['save_every']) == 0 or epoch == int(cfg['epochs']):
        save_torch(out/f'epoch_{epoch:03d}.pt', state)
    if stage == 'mae_pretraining':
        target = out/'backbone_last.pth'
        save_torch(target, {k:v.detach().cpu() for k,v in model.vit.state_dict().items()})
        save_json(out/'backbone_manifest.json', {'stage':stage,'architecture':ARCH,
                  'epoch':epoch,'optimizer_steps':updates,'sha256':sha(target),
                  'weights':str(target),'initialization':'random_no_public_or_author_checkpoint',
                  'unused_classifier':'head.weight and head.bias are zero, frozen, and not used',
                  'normalization':{'mean':cfg['mean'],'std':cfg['std']},
                  'split_sha256':signature['split_sha256'],
                  'selection':'last_completed_epoch_not_selected_using_test'})
        save_json(out.parent/'latest_pretraining.json', {'directory':str(out),'backbone':str(target),
                                                         'epoch':epoch,'sha256':sha(target)})


def perform_check(model, dataset, cfg, device, result_path=None):
    model.to(device).train()
    before = model.vit.patch_embed.proj.weight.detach().clone()
    images = torch.stack([dataset[0],dataset[min(1,len(dataset)-1)]]).to(device)
    amp = bool(cfg['amp']) and device.type=='cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    with torch.cuda.amp.autocast(enabled=amp):
        loss, info = model(images)
    if not torch.isfinite(loss):
        raise FloatingPointError('Pretraining check produced nonfinite loss.')
    scaler.scale(loss).backward()
    gradients = {key:float(value.grad.float().norm()) for key,value in model.named_parameters()
                 if key in ['vit.patch_embed.proj.weight','vit.blocks.0.attn.qkv.weight',
                            'vit.blocks.11.attn.qkv.weight','projection.weight','pixels.weight']}
    if len(gradients) != 5 or not all(math.isfinite(v) and v>0 for v in gradients.values()):
        raise RuntimeError(f'Encoder/decoder gradient check failed: {gradients}')
    if not torch.equal(before,model.vit.patch_embed.proj.weight):
        raise RuntimeError('Read-only gradient check unexpectedly changed parameters.')
    result = {'training_started':False,'optimizer_updates':0,'formal_checkpoint_created':False,
              'initialization':'random','loss':float(loss.detach()),'grad_norms':gradients,
              'mask':info,'training_groups':dataset.groups,'training_samples':len(dataset),
              'test_groups_indexed':False,'device':str(device),
              'amp':amp,'gradient_scale':float(scaler.get_scale()),'checked_batch_size':len(images)}
    save_json(result_path or ROOT/'checks/pretrain_check.json',result)
    print(result,flush=True)


def run_pretrain(args, cfg):
    seed_all(int(cfg['seed']));cv2.setNumThreads(0)
    manifest = load_split();device = device_for(args)
    dataset = PersonCrops(manifest,cfg)
    print('Training groups:',', '.join(dataset.groups),flush=True)
    print('Training person crops:',len(dataset),'Test groups indexed: 0',flush=True)
    model = MaskedPretrainer(cfg)
    if args.check:
        perform_check(model,dataset,cfg,device,getattr(args,'check_output',None))
        return
    out = output_directory('pretrain',args.resume)
    signature = training_signature('mae_pretraining',cfg)
    signature['device_type'] = device.type
    check_resume_before_writing(args.resume,signature)
    with (out/'training.log').open('a',encoding='utf-8') as log, contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            save_json(out/'configuration.json',signature)
            save_json(out/'environment.json',environment(device))
            save_json(out/'training_data.json',{'groups':dataset.groups,'person_crops':len(dataset),'images':len(dataset.images),
                                               'test_groups_indexed':False,'shared_image_policy':manifest['shared_image_policy']})
            print('Run directory:',out,flush=True)
            print('Random initialization; no public/author weights loaded.',flush=True)
            model.to(device)
            initial_patch_weight = model.vit.patch_embed.proj.weight.detach().clone()
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=cfg['learning_rate'],betas=(.9,.95),weight_decay=cfg['weight_decay'])
            amp = bool(cfg['amp']) and device.type=='cuda'
            scaler = torch.cuda.amp.GradScaler(enabled=amp)
            first, updates = restore(args.resume,model,optimizer,scaler,signature)
            for epoch in range(first,int(cfg['epochs'])):
                model.train();loader = loader_for(dataset,epoch,cfg,device=device)
                optimizer.zero_grad(set_to_none=True)
                total = count = 0;start = time.perf_counter()
                for i, images in enumerate(loader):
                    rate = cosine_lr(epoch+(i+1)/len(loader),cfg['epochs'],cfg['learning_rate'],
                                     cfg['minimum_learning_rate'],cfg['warmup_epochs'])
                    for group in optimizer.param_groups:group['lr']=rate
                    images = images.to(device,non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=amp):
                        loss,_ = model(images)
                    if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite pretraining loss at epoch {epoch+1}, batch {i+1}')
                    accumulation = int(cfg['accumulation_steps'])
                    group_start = (i//accumulation)*accumulation
                    denominator = min(accumulation,len(loader)-group_start)
                    scaler.scale(loss/denominator).backward()
                    if (i+1)%accumulation==0 or i+1==len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
                        old_scale = scaler.get_scale()
                        scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                        updates += int(scaler.get_scale() >= old_scale)
                    total += float(loss.detach())*len(images);count+=len(images)
                    if (i+1)%50==0 or i+1==len(loader):
                        print(f'epoch={epoch+1}/{cfg["epochs"]} batch={i+1}/{len(loader)} loss={total/count:.6f} lr={rate:.3g} elapsed={time.perf_counter()-start:.1f}s',flush=True)
                average = total/count
                if updates == 0 or torch.equal(initial_patch_weight,model.vit.patch_embed.proj.weight):
                    raise RuntimeError('Encoder weights did not update; refusing to export an untrained backbone.')
                append_history(out,epoch+1,average,rate,count,updates,time.perf_counter()-start)
                save_epoch(out,'mae_pretraining',model,optimizer,scaler,signature,epoch+1,updates,average,cfg)
                save_json(out/'status.json',{'state':'running','completed_epoch':epoch+1,'optimizer_steps':updates})
            save_json(out/'status.json',{'state':'complete','completed_epoch':cfg['epochs'],'optimizer_steps':updates})
            print('Pretraining complete. Backbone:',out/'backbone_last.pth',flush=True)
            print('Next optional stage: run finetune.py. No test-set selection was performed.',flush=True)
        except BaseException:
            error = traceback.format_exc();print(error,flush=True)
            save_json(out/'status.json',{'state':'interrupted_or_failed','error':error})
            raise


def own_backbone(path):
    if path is None:
        path = saved_checkpoint('latest_pretraining.json', 'backbone')
    path = Path(path).resolve()
    provenance = read(path.parent/'backbone_manifest.json')
    if provenance['stage']!='mae_pretraining' or provenance['optimizer_steps']<1 or provenance['sha256']!=sha(path):
        raise ValueError('Expected a verified backbone produced by this new pretraining pipeline.')
    return path,provenance


def appearance_objective(model, features, sizes):
    import config as C
    from association.matrix import affinity
    from losses.official import pairwise_loss_consider_zero_case, triplewise_loss_consider_zero_case

    _, blocks, _ = affinity(features, sizes)
    loss = C.pairwise_loss_weight * pairwise_loss_consider_zero_case(blocks)
    if len(sizes) > 2:
        loss = loss + C.triplewise_loss_weight * triplewise_loss_consider_zero_case(blocks)
    return loss


def check_original_lite(model, dataset, mean, std, device, objective, train_vit, train_stan):
    from association.matrix import affinity, assignment

    _, _, sizes, crops = dataset[0]
    features = model((torch.as_tensor(crops, device=device).float() / 255 - mean) / std)
    loss = objective(model, features, sizes)
    loss.backward()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss.')
    sections = (('ViT', model.backbone, model.backbone.vit.blocks[-1].attn.qkv.weight, train_vit),
                ('STAN-FC', model.stan, model.stan.fc4.weight, train_stan))
    for name, module, parameter, enabled in sections:
        if enabled:
            grad = parameter.grad
            if grad is None or not torch.isfinite(grad).all() or grad.norm() <= 0:
                raise ValueError(f'{name} gradient check failed.')
            print(f'{name} gradient norm: {grad.norm().item():.6g}', flush=True)
        elif any(p.requires_grad or p.grad is not None for p in module.parameters()):
            raise ValueError(f'{name} must stay frozen for this stage.')
    if not train_stan:
        print('ViT pretraining backward check passed.', flush=True)
        return

    raw_count = matched_count = checked = 0
    cross_view_blocks = ((0, 2), (2, 0), (1, 3), (3, 1))
    with torch.no_grad():
        for group in range(len(dataset.groups)):
            indices = [i for i, (index, _) in enumerate(dataset.indices) if index == group]
            sample_count = min(8, len(indices))
            for k in range(sample_count):
                _, _, sizes, crops = dataset[indices[k * len(indices) // sample_count]]
                if len(sizes) != 4:
                    continue
                features = model((torch.as_tensor(crops, device=device).float() / 255 - mean) / std)
                _, raw_blocks, matrix = affinity(features, sizes)
                scores = model.stan(matrix[None])[0]
                scores = (scores + scores.T) / 2
                trained_blocks = [row.split(sizes, dim=1) for row in scores.split(sizes, dim=0)]
                for left, right in cross_view_blocks:
                    raw_count += int(assignment(raw_blocks[left][right], .5).sum())
                    matched_count += int(assignment(trained_blocks[left][right], .5).sum())
                checked += 1
    print(f'Lite backward check passed (ViT updates: {train_vit}). Cross-view candidates across {checked} training windows '
          f'(both directions): raw pseudo-labels={raw_count}, pretrained STAN-FC={matched_count}.', flush=True)


def run_finetune(args,cfg):
    seed_all(int(cfg['seed']));cv2.setNumThreads(0)
    manifest=load_split();device=device_for(args)
    stan_path = getattr(args, 'stan', None)
    vit_pretrain = getattr(args, 'vit_pretrain', False)
    original_lite = vit_pretrain or stan_path is not None
    train_vit = original_lite and not getattr(args, 'freeze_vit', False)
    if original_lite:
        path = args.backbone.resolve(strict=True)
        if not vit_pretrain:
            manifest_path = path.parent / 'backbone_manifest.json'
            if manifest_path.is_file():
                provenance = read(manifest_path)
                if provenance.get('stage') == 'vit_pretraining' and (
                        provenance.get('sha256') != sha(path)
                        or provenance.get('split_sha256') != sha(ROOT/'data/dataset_split.json')
                        or provenance.get('normalization') != {'mean':cfg['mean'], 'std':cfg['std']}):
                    raise ValueError('ViT pretraining weight, split, or normalization differs from its manifest.')
    else:
        path,provenance=own_backbone(args.backbone)
        if provenance['split_sha256']!=sha(ROOT/'data/dataset_split.json'):
            raise ValueError('Pretraining and fine-tuning splits differ.')
        if provenance['normalization']!={'mean':cfg['mean'],'std':cfg['std']}:
            raise ValueError('Normalization must match the self-trained backbone.')
    if stan_path is not None:
        stan_path = stan_path.resolve(strict=True)
        source = torch.load(stan_path, map_location='cpu', weights_only=True)
        if (source.get('stage') != 'stan_fc_pretraining' or source.get('optimizer_steps', 0) < 1
                or source.get('stan_sha256') != sha(LITE/'models/stan_fc.py')):
            raise ValueError('Expected a compatible stan_last.pth exported by STAN-FC pretraining.')
    dataset=SynchronizedPairs(manifest)
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=TrainableLite(state).to(device)
    if original_lite:
        if stan_path is not None:
            model.stan.load_state_dict(source['model'], strict=True)
        normalization = model.backbone.vit.pretrained_cfg
        if any(tuple(cfg[key]) != tuple(normalization[key]) for key in ('mean', 'std')):
            raise ValueError('Lite normalization must match the loaded ViT recipe.')
        blocks = cfg['unfreeze_last_blocks'] if train_vit else 0
        model.set_stage(train_vit, blocks)
        if train_vit and blocks == len(model.backbone.vit.blocks):
            model.backbone.requires_grad_(True)
            model.backbone.vit.head.requires_grad_(False)
        if vit_pretrain:
            model.stan.requires_grad_(False)
    sys.path.insert(0,str(LITE))
    from losses.objective import objective
    criterion = appearance_objective if vit_pretrain else objective
    mean=torch.tensor(cfg['mean'],device=device).view(1,3,1,1)
    std=torch.tensor(cfg['std'],device=device).view(1,3,1,1)
    if args.check and original_lite:
        check_original_lite(model, dataset, mean, std, device, criterion, train_vit, not vit_pretrain)
        return
    if args.check:
        model.set_stage(True,int(cfg['unfreeze_last_blocks']))
        _,_,sizes,crops=dataset[0]
        images=(torch.as_tensor(crops,device=device).float()/255-mean)/std
        features=model(images)
        loss=objective(model,features,sizes);loss.backward()
        norm=float(model.backbone.vit.blocks[-1].attn.qkv.weight.grad.norm())
        if not torch.isfinite(loss) or not math.isfinite(norm) or norm<=0:
            raise RuntimeError('Fine-tuning encoder gradient check failed.')
        save_json(ROOT/'checks/finetune_check.json',{'optimizer_updates':0,'loss':float(loss.detach()),
                  'last_encoder_block_grad_norm':norm,'backbone':str(path),'training_pairs':len(dataset)})
        print('Fine-tuning gradient check passed; no optimizer step or checkpoint saved.',flush=True)
        return
    stage = 'vit_pretraining' if vit_pretrain else 'lite_finetuning'
    signature=training_signature(stage,cfg)
    signature['device_type']=device.type
    signature['backbone_sha256']=sha(path)
    if vit_pretrain:
        signature['protocol'] = 'vit_appearance_consistency'
    elif original_lite:
        signature.update(protocol='joint_vit_stan_fc' if train_vit else 'frozen_vit_stan_fc',
                         stan_init_sha256=sha(stan_path))
    check_resume_before_writing(args.resume,signature)
    prefix = 'pretrain_vit' if vit_pretrain else ('finetune_lite' if original_lite else 'finetune')
    out=output_directory(prefix,args.resume)
    with (out/'training.log').open('a',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            save_json(out/'configuration.json',signature)
            save_json(out/'environment.json',environment(device))
            print('Training directory:',out,'ViT initialization:',path,flush=True)
            if original_lite:
                groups = []
                if train_vit:
                    key = 'vit_pretrain_learning_rate' if vit_pretrain else 'backbone_learning_rate'
                    groups.append({'params': [p for p in model.backbone.parameters() if p.requires_grad],
                                   'lr': cfg[key]})
                    print(f'Training the last {blocks} ViT blocks.', flush=True)
                if not vit_pretrain:
                    groups.append({'params': model.stan.parameters(), 'lr': cfg['head_learning_rate']})
                    print('Pretrained STAN-FC:', stan_path, flush=True)
                optimizer=torch.optim.Adam(groups)
            else:
                optimizer=torch.optim.AdamW([
                    {'params':model.eventual_backbone_parameters(int(cfg['unfreeze_last_blocks'])),'lr':cfg['backbone_learning_rate']},
                    {'params':model.stan.parameters(),'lr':cfg['head_learning_rate']},
                ],weight_decay=cfg['weight_decay'])
            base_rates = [group['lr'] for group in optimizer.param_groups]
            amp=bool(cfg['amp']) and device.type=='cuda';scaler=torch.cuda.amp.GradScaler(enabled=amp)
            first,updates=restore(args.resume,model,optimizer,scaler,signature)
            for epoch in range(first,int(cfg['epochs'])):
                if not original_lite:
                    model.set_stage(epoch>=int(cfg['head_only_epochs']),int(cfg['unfreeze_last_blocks']))
                loader=loader_for(dataset,epoch,cfg,pairs=True,device=device)
                optimizer.zero_grad(set_to_none=True);total=count=0;start=time.perf_counter()
                if original_lite:
                    for group, rate in zip(optimizer.param_groups, base_rates):
                        group['lr'] = cosine_lr(epoch, cfg['epochs'], rate, rate * cfg['minimum_lr_ratio'])
                for i,(_,_,sizes,crops) in enumerate(loader):
                    if not original_lite:
                        ratio=cosine_lr(epoch+(i+1)/len(loader),cfg['epochs'],1.,cfg['minimum_lr_ratio'])
                        optimizer.param_groups[0]['lr']=cfg['backbone_learning_rate']*ratio
                        optimizer.param_groups[1]['lr']=cfg['head_learning_rate']*ratio
                    images=(torch.as_tensor(crops,device=device).float()/255-mean)/std
                    with torch.cuda.amp.autocast(enabled=amp):features=model(images)
                    # Existing SVD/matrix objectives stay float32 while retaining encoder gradients.
                    loss=criterion(model,features.float(),sizes)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fine-tuning loss')
                    accumulation=int(cfg['accumulation_steps']);group_start=(i//accumulation)*accumulation
                    denominator=min(accumulation,len(loader)-group_start)
                    scaler.scale(loss/denominator).backward()
                    if (i+1)%accumulation==0 or i+1==len(loader):
                        scaler.unscale_(optimizer)
                        if train_vit or not original_lite:
                            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
                        old_scale=scaler.get_scale()
                        scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                        updates+=int(scaler.get_scale()>=old_scale)
                    total+=float(loss.detach());count+=1
                    if (i+1)%50==0 or i+1==len(loader):
                        print(f'epoch={epoch+1}/{cfg["epochs"]} pair={i+1}/{len(loader)} loss={total/count:.6f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
                average=total/count
                append_history(out,epoch+1,average,optimizer.param_groups[-1]['lr'],count,updates,time.perf_counter()-start)
                save_epoch(out,stage,model,optimizer,scaler,signature,epoch+1,updates,average,cfg)
                if not original_lite:
                    save_json(out.parent/'latest_finetuning.json',{'checkpoint':str(out/'last.pt'),'epoch':epoch+1})
                save_json(out/'status.json',{'state':'running','completed_epoch':epoch+1,'optimizer_steps':updates})
            if updates < 1:
                raise RuntimeError('No optimizer updates succeeded.')
            if vit_pretrain:
                target = out / 'backbone_last.pth'
                save_torch(target, {key: value.detach().cpu() for key, value in model.backbone.vit.state_dict().items()})
                provenance = {'stage':stage, 'architecture':ARCH, 'epoch':cfg['epochs'], 'optimizer_steps':updates,
                              'sha256':sha(target), 'init_sha256':signature['backbone_sha256'],
                              'split_sha256':signature['split_sha256'],
                              'normalization':{'mean':cfg['mean'], 'std':cfg['std']}}
                save_json(out/'backbone_manifest.json', provenance)
            save_json(out/'status.json',{'state':'complete','completed_epoch':cfg['epochs'],'optimizer_steps':updates})
            if vit_pretrain:
                save_json(out.parent/'latest_vit_pretraining.json',{'backbone':str(target),'epoch':cfg['epochs']})
                print('ViT pretraining complete:', target, flush=True)
                return
            if original_lite:
                save_json(out.parent/'latest_lite_finetuning.json',{'checkpoint':str(out/'last.pt'),'epoch':cfg['epochs']})
            print('Fine-tuning complete:',out/'last.pt',flush=True)
        except BaseException:
            error=traceback.format_exc();print(error,flush=True)
            save_json(out/'status.json',{'state':'interrupted_or_failed','error':error})
            raise
