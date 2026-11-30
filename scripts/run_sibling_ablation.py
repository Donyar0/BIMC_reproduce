"""Module-one replacement experiments, no MGC/NN or score ensemble."""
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
from models.bimc import BiMC
from models.sibling_text import train_sibling,neighbors
from datasets.data_manager import DatasetManager
from utils.evaluator import AccuracyEvaluator

def unit(x):
    return F.normalize(x.float(),dim=-1)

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
    cfg.SEED=a.seed; cfg.DEVICE.GPU_ID=a.gpu
    cfg.TRAINER.BiMC.USING_ENSEMBLE=False
    cfg.freeze()
    set_seed(a.seed); set_gpu(a.gpu)
    dm=DatasetManager(cfg)
    device=cfg.DEVICE.DEVICE_NAME
    model=BiMC(cfg,dm.template,device).eval().requires_grad_(False)
    evaluator=AccuracyEvaluator(dm.class_index_in_task)
    beta=cfg.DATASET.BETA
    lam=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
    nbase=len(dm.class_index_in_task[0])
    out=Path(a.output)/cfg.DATASET.NAME.lower()/('seed_'+str(a.seed)+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    banks={}; rawbanks={}; visual=[]; rawvisual=[]; namesbank=[]; anchorbank=[]
    rows=[]; geometry=[]; details=[]; learned={}
    for task in range(dm.num_tasks):
        ids=list(map(int,dm.class_index_in_task[task])); start=ids[0]
        if ids!=list(range(start,start+len(ids))): raise ValueError('Class order')
        names=np.array(dm.class_names)[ids]
        loader=dm.get_dataloader(task,source='train',mode='test',accumulate_past=False)
        with torch.no_grad():
            t,_=model.inference_text_feature(names,dm.template,start)
            d,dy,dp=model.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
            z,y,v=model.inference_all_img_feature(loader,start)
            if y.unique().tolist()!=ids: raise ValueError('Support label order')
            native=(1-lam)*t+lam*dp
            t=unit(t); d=unit(d); dy=dy.to(device); z=unit(z)
            rawvisual.append(unit(v))
            if task==0: base_v=v
            elif cfg.TRAINER.BiMC.VISION_CALIBRATION: v=model.soft_calibration(base_v,v)
            visual.append(v)
            namesbank.append(t); anchorbank.append(unit(native))
            allnames=torch.cat(namesbank); allanchors=torch.cat(anchorbank)
            allv=torch.cat(visual)
            local={'baseline':native,'baselineunit':unit(native),'name':t}
        specs={'C1':(False,False),'C2':(True,False),'C3':(True,True),'C4':(False,True)}
        for key,(context,hard) in specs.items():
            if task==0:
                m,h=train_sibling(z,y,allanchors,allnames,a,context,hard,a.seed)
                learned[key]=m
                save(out/(key+'_train.csv'),h)
                torch.save(dict(state_dict=m.state_dict(),context=context,hard=hard,
                                strength=a.strength),out/(key+'.pt'))
            with torch.no_grad():
                # Raw seen text bank is immutable; previous learned outputs
                # are never recomputed when a new session arrives.
                local[key]=learned[key](allanchors,allnames,a.neighbors)[start:]
                idx=neighbors(allnames,a.neighbors)[start:]
                details.append(dict(session=task,experiment=key,
                    pseudo_siblings=idx.cpu().tolist()))

        for key,p in local.items():
            banks.setdefault(key,[]).append(p.detach())
            for j,c in enumerate(ids):
                geometry.append(dict(session=task,experiment=key,class_id=c,
                    anchor_cos=float(unit(p[j])@t[j]),visual_cos=float(unit(p[j])@unit(v[j])),
                    prototype_norm=float(p[j].float().norm())))
        with torch.no_grad():
            texts={k:torch.cat(vv) for k,vv in banks.items()}
            scores={}; targets=[]
            for batch in dm.get_dataloader(task,source='test',mode='test'):
                images,labels=model.parse_batch(batch)
                q=F.normalize(model.extract_img_feature(images),dim=-1)
                targets.append(labels.cpu())
                for key,p in texts.items():
                    fused=F.normalize(beta*p.to(allv.dtype)+(1-beta)*allv,dim=-1)
                    scores.setdefault(key+'_proto',[]).append((q@fused.T).float().cpu())
                    scores.setdefault(key+'_text',[]).append((q.float()@unit(p).T).cpu())
                    # Raw unnormalized prototype score; relevant for TPB equivalence.
                    scores.setdefault(key+'_rawtext',[]).append((q.float()@p.float().T).cpu())

            ytest=torch.cat(targets).long()
            if ytest.unique().tolist()!=list(range(len(allv))): raise ValueError('Test class order')
            scores={k:torch.cat(vv) for k,vv in scores.items()}
            novel=ytest>=nbase
            for key,s in scores.items():
                if not torch.isfinite(s).all(): raise RuntimeError('Nonfinite scores: '+key)
                m=evaluator.calc_accuracy(s,ytest,task)
                pred=s.argmax(1)
                margin=s.gather(1,ytest[:,None]).squeeze(1)-s.scatter(1,ytest[:,None],-float('inf')).max(1).values
                ref=scores['baseline_'+key.split('_')[-1]].argmax(1).eq(ytest)
                good=pred.eq(ytest)
                rows.append(dict(experiment=key,session=task,**m,novel_micro=pct(good[novel]),
                    novel_to_base_pct=pct(pred[novel]<nbase),base_to_novel_pct=pct(pred[~novel]>=nbase),
                    base_margin=float(margin[~novel].mean()),novel_margin=float(margin[novel].mean()) if novel.any() else None,
                    novel_correct_to_wrong=pct((ref&~good)[novel]),novel_wrong_to_correct=pct((~ref&good)[novel])))
                print(key,task,m['mean_acc'],flush=True)
        save(out/'metrics.csv',rows); save(out/'geometry.csv',geometry)
        (out/'details.json').write_text(json.dumps(details,indent=2))
        torch.save({k:torch.cat(vv).cpu() for k,vv in banks.items()},out/('prototypes_session%d.pt'%task))
        del z,y,d,dy
    summary=[]
    for key in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==key]; last=rr[-1]
        summary.append(dict(experiment=key,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],final_novel=last['inc_avg_acc'],
            final_novel_micro=last['novel_micro'],final_harmonic=last['harmonic_acc'],
            novel_to_base_pct=last['novel_to_base_pct']))
    save(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg',required=True)
    p.add_argument('--train_cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--gpu',default='0;')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--way',type=int,default=20)
    p.add_argument('--shot',type=int,default=5)
    p.add_argument('--queries',type=int,default=5)
    p.add_argument('--neighbors',type=int,default=3)
    p.add_argument('--strength',type=float,default=.2)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--anchor-weight',type=float,default=1.)
    p.add_argument('--sibling-weight',type=float,default=.2)
    p.add_argument('--output',default='output/bimc_sibling')
    a=p.parse_args()
    if min(a.epochs,a.iterations,a.shot,a.queries,a.neighbors)<1 or a.way<2 or not 0<a.strength<=1:
        p.error('Invalid episode settings')
    run(a)
