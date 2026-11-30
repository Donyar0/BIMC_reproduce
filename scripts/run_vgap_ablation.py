"""Run controlled VGAP ablations without modifying the original BiMC pipeline."""
import argparse
import csv
import json
import sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from main import setup_cfg
from utils.util import set_seed,set_gpu
from engine.vgap_trainer import class_tokens,cache_support,train_variant,generate

# Same shared learnable context and SAR across learned variants.
VARIANTS={
    'V1':('prompt',0.,False),
    'V2':('vgap',.99,False),
    'V3':('prompt',0.,True),
    'V4':('vgap',.99,True),
    'V5':('vgap',.2,True),
    'V6':('mean',.2,True),
}


def save(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


def pct(x):
    return float(x.float().mean()*100) if x.numel() else None


def run(a):
    cfg=setup_cfg(a.data_cfg,a.train_cfg)
    cfg.defrost()
    cfg.SEED=a.seed
    cfg.DEVICE.GPU_ID=a.gpu
    cfg.freeze()
    set_seed(a.seed); set_gpu(a.gpu)
    from engine.engine import Runner
    runner=Runner(cfg)
    model=runner.model.module if runner.is_distributed else runner.model
    model.eval().requires_grad_(False)
    clip=model.clip_model
    dm=runner.data_manager
    device=runner.device
    nbase=len(dm.class_index_in_task[0])
    beta=cfg.DATASET.BETA
    alpha=cfg.DATASET.ENSEMBLE_ALPHA
    lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
    out=Path(a.output)/cfg.DATASET.NAME.lower()/('seed_'+str(a.seed)+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    states=[]; banks={}; models={}; rows=[]; geometry=[]; checks=[]
    for task in range(dm.num_tasks):
        ids=list(map(int,dm.class_index_in_task[task]))
        start=ids[0]
        if ids!=list(range(start,start+len(ids))):
            raise ValueError('Noncontiguous class IDs')
        names=np.array(dm.class_names)[ids]
        loader=dm.get_dataloader(task,source='train',mode='test',accumulate_past=False)
        with torch.no_grad():
            st=model.build_task_statistics(names,loader,class_index=dm.class_index_in_task[task],
                calibrate_novel_vision_proto=cfg.TRAINER.BiMC.VISION_CALIBRATION)
            if not torch.equal(st['images_targets'].cpu(),torch.as_tensor(loader.dataset.labels)):
                raise RuntimeError('Support index alignment failed')
            tokens=class_tokens(names,dm.template,device)
            anchors=F.normalize(clip.encode_text(tokens).float(),dim=-1)
            if not torch.allclose(anchors,st['text_features'].float(),atol=.002,rtol=.002):
                raise RuntimeError('Text tokenization differs from BiMC')
            # Separate generator preserves original NumPy incremental support draws.
            cache=cache_support(clip,loader,ids,a.cache_per_class if task==0 else len(loader.dataset),
                                a.seed+task,device)
        if task==0:
            for key in a.variants:
                mode,gamma,pseudo=VARIANTS[key]
                m,h=train_variant(clip,cache,st['images_features'],st['images_targets'],
                    tokens,anchors,a,mode,gamma,pseudo,a.seed,device)
                models[key]=m
                save(out/(key+'_train.csv'),h)
                torch.save(dict(state_dict=m.state_dict(),mode=mode,gamma=gamma,
                                prototypes=a.prototypes),out/(key+'.pt'))
        with torch.no_grad():
            native=(1-lam)*st['text_features']+lam*st['description_proto']
            local={'V0':native,'name':st['text_features']}
            for key,m in models.items():
                local[key]=generate(clip,m,cache,tokens,device).to(native.dtype)
                for i,c in enumerate(ids):
                    t=local[key][i].float()
                    geometry.append(dict(session=task,experiment=key,class_id=c,
                        group='base' if c<nbase else 'novel',support_count=len(cache[c]),
                        anchor_cos=float(F.cosine_similarity(t,anchors[i],dim=0)),
                        visual_cos=float(F.cosine_similarity(t,st['image_proto'][i].float(),dim=0))))
            for key,t in local.items():
                banks.setdefault(key,[]).append(t)
            del cache
            states.append(st)
            merged=runner.merge_dicts(states)
            v=merged['image_proto']; d=merged['description_features']
            dy=merged['description_targets'].to(device)
            nc=len(v)
            if nc!=start+len(ids) or sorted(dy.unique().tolist())!=list(range(nc)):
                raise RuntimeError('Class ordering mismatch')
            texts={key:torch.cat(parts) for key,parts in banks.items()}
            inv=torch.pinverse(merged['cov_image'].float()).to(v.dtype)
            scores={}; targets=[]
            for batch in dm.get_dataloader(task,source='test',mode='test'):
                images,y=runner.parse_batch(batch)
                z=F.normalize(model.extract_img_feature(images),dim=-1)
                targets.append(y.cpu())
                diff=z[:,None,:]-v[None,:,:]
                cov=(-(diff@inv*diff).sum(-1)/512).softmax(-1)
                sim=z@d.T
                knn=torch.stack([sim[:,dy==c].max(1).values for c in range(nc)],1).softmax(-1)
                def add(key,s):
                    scores.setdefault(key,[]).append(s.float().cpu())
                for key,t in texts.items():
                    p=F.normalize(beta*t+(1-beta)*v,dim=-1)
                    prob=(z@p.T).softmax(-1)
                    ens=torch.cat((alpha*prob[:,:nbase]+(1-alpha)*cov[:,:nbase],
                                  alpha*prob[:,nbase:]+(1-alpha)*knn[:,nbase:]),1)
                    add(key+'_text',z@F.normalize(t,dim=-1).T)
                    add(key+'_proto',prob); add(key+'_ensemble',ens)
                    if key=='V0' and len(targets)==1:
                        orig=model.forward_ours(images,nc,nbase,v,merged['cov_image'],
                            merged['description_proto'],d,merged['description_targets'],
                            merged['text_features'],beta)
                        expected=ens if cfg.TRAINER.BiMC.USING_ENSEMBLE else prob
                        err=float((orig-expected).abs().max())
                        agree=pct(orig.argmax(1)==expected.argmax(1))
                        checks.append(dict(session=task,max_score_diff=err,pred_agreement=agree))
                        if err>.002:
                            raise RuntimeError('Native BiMC score mismatch')
            y=torch.cat(targets).long()
            scores={k:torch.cat(s) for k,s in scores.items()}
            if sorted(y.unique().tolist())!=list(range(nc)):
                raise RuntimeError('Unexpected test labels')
            novel=y>=nbase
            for key,s in scores.items():
                if not torch.isfinite(s).all():
                    raise RuntimeError('Nonfinite logits '+key)
                m=runner.evaluator.calc_accuracy(s,y,task)
                pred=s.argmax(1)
                positive=s.gather(1,y[:,None]).squeeze(1)
                negative=s.scatter(1,y[:,None],float('-inf')).max(1).values
                margin=positive-negative
                head=key.split('_')[-1]
                ref=scores['V0_'+head].argmax(1).eq(y)
                correct=pred.eq(y)
                rows.append(dict(experiment=key,session=task,**m,
                    novel_micro=pct(correct[novel]),
                    novel_to_base_pct=pct(pred[novel]<nbase),
                    base_to_novel_pct=pct(pred[~novel]>=nbase),
                    base_margin=float(margin[~novel].mean()),
                    novel_margin=float(margin[novel].mean()) if novel.any() else None,
                    novel_correct_to_wrong=pct((ref&~correct)[novel]),
                    novel_wrong_to_correct=pct((~ref&correct)[novel])))
                print(key,task,m['mean_acc'],flush=True)
            save(out/'metrics.csv',rows); save(out/'geometry.csv',geometry)
            save(out/'baseline_check.csv',checks)
    summary=[]
    for key in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==key]
        last=rr[-1]
        summary.append(dict(experiment=key,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],
            final_novel=last['inc_avg_acc'],final_novel_micro=last['novel_micro'],
            final_harmonic=last['harmonic_acc'],novel_to_base_pct=last['novel_to_base_pct']))
    save(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg',required=True)
    p.add_argument('--train_cfg',default='configs/trainers/bimc_ensemble.yaml')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--gpu',default='0;')
    p.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--way',type=int,default=10)
    p.add_argument('--shot',type=int,default=5)
    p.add_argument('--rich-shot',type=int,default=10)
    p.add_argument('--queries',type=int,default=5)
    p.add_argument('--cache-per-class',type=int,default=16)
    p.add_argument('--prototypes',type=int,default=14)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--sar',type=float,default=1.)
    p.add_argument('--output',default='output/bimc_vgap')
    a=p.parse_args()
    if min(a.epochs,a.iterations,a.way,a.shot,a.rich_shot,a.queries,a.prototypes)<1 or a.way<2 or a.cache_per_class<max(a.shot,a.rich_shot):
        p.error('Invalid episode settings')
    run(a)
