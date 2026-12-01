"""Offline experiment cache; each session has separate train and test files."""
import hashlib
import json
from pathlib import Path
import torch
from yacs.config import CfgNode


def load_merged_lora(model, cfg, output):
    run=Path(cfg.LORA.REUSE_RUN).expanduser().resolve()
    old=CfgNode.load_cfg((run/'config.yaml').read_text())
    # Reject mismatched seed, dataset, backbone, precision and LoRA settings.
    for key in ('SEED','DATASET','MODEL'):
        if old[key]!=cfg[key]:
            raise ValueError(f'LoRA source config differs: {key}')
    if old.TRAINER.BiMC.PREC!=cfg.TRAINER.BiMC.PREC:
        raise ValueError('LoRA precision mismatch')
    current=dict(cfg.LORA); current.pop('REUSE_RUN',None)
    previous=dict(old.LORA); previous.pop('REUSE_RUN',None)
    if current!=previous:
        raise ValueError('LoRA training settings mismatch')
    source=run/'base_lora_merged_visual.pt'
    model.merge_vision_lora()
    state=torch.load(source,map_location='cpu',weights_only=True)
    model.clip_model.visual.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    # Preserve the original checkpoint bytes for a stable cache identity.
    import shutil
    shutil.copyfile(source, output/'base_lora_merged_visual.pt')
    print(f'Reused merged Base LoRA: {source}',flush=True)


def cache_directory(cfg, output, class_groups, class_names):
    if not cfg.FLOW.FEATURE_CACHE:
        return None
    if not cfg.LORA.ENABLED or cfg.FLOW.BIMC_BLEND_LAMBDA>=0:
        raise ValueError('Feature cache requires merged LoRA and no BiMC score blend')
    h=hashlib.sha256()
    with (output/'base_lora_merged_visual.pt').open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    h.update(Path(cfg.DATASET.GPT_PATH).read_bytes())
    identity=dict(encoder=h.hexdigest(),seed=cfg.SEED,dataset=cfg.DATASET.dump(),
        model=cfg.MODEL.dump(),bimc=cfg.TRAINER.BiMC.dump(),
        dataloader=cfg.DATALOADER.dump(),tta=cfg.FLOW.TTA,tta_proto=cfg.FLOW.TTA_PROTOTYPES,
        classes=[[int(x) for x in group] for group in class_groups],
        names=[str(x) for x in class_names],version=1)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder=Path(cfg.FLOW.FEATURE_CACHE)/key
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def atomic_save(value,path):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def train_statistics(path,model,names,loader,class_ids,cfg,device):
    if path is not None and path.exists():
        stats=torch.load(path,map_location=device,weights_only=True)
        if stats['class_index']!=[int(c) for c in class_ids]:
            raise ValueError('Cached class IDs mismatch')
        if int(class_ids[0])==0:
            model.base_vision_prototype=stats['image_proto']
        print(f'Loaded session training features: {path}',flush=True)
        return stats
    stats=model.build_task_statistics(names,loader,class_index=class_ids,
        calibrate_novel_vision_proto=cfg.TRAINER.BiMC.VISION_CALIBRATION,
        calculate_covariance=cfg.FLOW.BIMC_BLEND_LAMBDA>=0)
    if path is not None:
        data={k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in stats.items()}
        data['class_index']=[int(c) for c in class_ids]
        data['sample_cnt']=int(data['sample_cnt'])
        atomic_save(data,path)
    return stats
