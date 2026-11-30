"""Controlled module combinations on frozen CLIP. Train only on base data."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from main import setup_cfg
from utils.util import set_gpu,set_seed
from engine.engine import Runner
from run_few_to_many import extract_test,write_csv
from eval_flow_ablation import metrics
from single_flow.dpcl_adapter import train_adapter,transform
from single_flow.loop_classifier import train_classifier,initial_weights


def unit(x):
    return F.normalize(x,dim=-1)


@torch.no_grad()
def extract(runner,clip,task):
    dm=runner.data_manager
    ids=list(map(int,dm.class_index_in_task[task]))
    names=np.array(dm.class_names)[ids]
    loader=dm.get_dataloader(task,source='train',mode='test',accumulate_past=False)
    z,y,_=clip.inference_all_img_feature(loader,ids[0])
    z=unit(z.float()).cpu()
    y=y.cpu()
    t,_=clip.inference_text_feature(names,clip.template,ids[0])
    desc,dy,dp=clip.inference_all_description_feature(names,runner.cfg.DATASET.GPT_PATH,ids[0])
    if sorted(y.unique().tolist())!=ids:
        raise ValueError('Training class IDs differ')
    groups=[z[y==c] for c in ids]
    return ids,groups,t.float().cpu(),dp.float().cpu(),desc.float().cpu(),dy.cpu()


def make_state(groups,task,cfg,state):
    # Same vision calibration and class-count-weighted session covariance as BiMC.
    v=unit(torch.stack([g.mean(0) for g in groups]))
    z=torch.cat(groups)
    cov=torch.cov(z.T)
    b=cfg.TRAINER.BiMC
    gamma=b.GAMMA_BASE if task==0 else b.GAMMA_INC
    cov=cov+gamma*cov.diag().mean()*torch.eye(cov.shape[0])
    if task==0:
        state['base']=v
    elif b.VISION_CALIBRATION:
        weights=(b.TAU*v@state['base'].T).softmax(dim=-1)
        v=unit((1-b.LAMBDA_I)*v+b.LAMBDA_I*unit(weights@state['base']))
    n=len(v)
    old=state.get('n',0)
    state['cov']=cov if not old else (state['cov']*old+cov*n)/(old+n)
    state['n']=old+n
    state.setdefault('visual',[]).extend(v)
    state.setdefault('raw_visual',[]).extend(unit(g.mean(0)) for g in groups)
    state.setdefault('counts',[]).extend(len(g) for g in groups)
    state.setdefault('disp',[]).extend((g-g.mean(0)).square().sum(-1).mean() for g in groups)


@torch.no_grad()
def bimc_scores(z,state,text_raw,desc,dy,nbase,cfg,device):
    v=torch.stack(state['visual']).to(device)
    p=unit(cfg.DATASET.BETA*text_raw.to(device)+(1-cfg.DATASET.BETA)*v)
    inv=torch.pinverse(state['cov'].to(device).float())
    desc=desc.to(device); dy=dy.to(device)
    rows=[]; proto_rows=[]
    for q in z.split(512):
        q=q.to(device)
        prot=(q@p.T).softmax(-1)
        # Algebraically equal to negative squared Mahalanobis; avoid BxB temporary.
        qinv=q@inv
        md=-(qinv*q).sum(-1,keepdim=True)+2*qinv@v.T-(v@inv*v).sum(-1)[None]
        cov=(md/512).softmax(-1)
        d=q@desc.T
        knn=torch.stack([d[:,dy==i].max(-1).values for i in range(len(v))],dim=-1).softmax(-1)
        alpha=cfg.DATASET.ENSEMBLE_ALPHA
        out=torch.cat([alpha*prot[:,:nbase]+(1-alpha)*cov[:,:nbase],
                       alpha*prot[:,nbase:]+(1-alpha)*knn[:,nbase:]],dim=-1)
        rows.append(out.cpu()); proto_rows.append(prot.cpu())
    return torch.cat(rows),torch.cat(proto_rows)


def train_loop(groups,text,a,cfg,device,stable):
    return train_classifier(groups,text,mode='shared',depth=4,deep=True,
        epochs=a.loop_epochs,iterations=a.iterations,hidden=a.hidden,heads=4,
        shot=cfg.DATASET.NUM_INC_SHOT,old_support=128,queries=8,lr=a.lr,
        seed=cfg.SEED,device=device,max_drift=a.max_drift if stable else None,
        max_update=a.max_update,temperature=.05,retention=.2,anchor=.5)


@torch.no_grad()
def loop_scores(z,state,text,model,nbase,start,task,device):
    v=torch.stack(state['raw_visual']).to(device)
    t=text.to(device)
    count=torch.tensor(state['counts'],device=device)
    disp=torch.stack(state['disp']).to(device)
    base=torch.arange(len(v),device=device)<nbase
    current=torch.arange(len(v),device=device)>=start if task else torch.zeros_like(base)
    init=initial_weights(v,t,count)
    w=model(v,t,count,base,current,disp,initial=init)[-1]
    return z@w.cpu().T,(w-init).norm(dim=-1).mean().item()


def run(a):
    cfg=setup_cfg(a.data_cfg,a.train_cfg)
    cfg.defrost()
    if a.seed is not None:
        cfg.SEED=a.seed
    if a.gpu is not None:
        cfg.DEVICE.GPU_ID=a.gpu
    cfg.TRAINER.BiMC.USING_ENSEMBLE=True
    cfg.freeze()
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    runner=Runner(cfg)
    clip=runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device=runner.device
    out=Path(a.output)/cfg.DATASET.NAME.lower()/(
        f'seed_{cfg.SEED}_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    adapters={'raw':None}
    virtuals={}; loops={}; states={}; rows=[]; drifts=[]
    text_rows=[]; desc_rows=[]; dy_rows=[]
    for task in range(runner.data_manager.num_tasks):
        ids,groups,t,dp,desc,dy=extract(runner,clip,task)
        start=len(text_rows)
        if ids!=list(range(start,start+len(ids))):
            raise ValueError('Unexpected class ordering')
        if task and any(len(g)!=cfg.DATASET.NUM_INC_SHOT for g in groups):
            raise ValueError('Unexpected shot count')
        tw=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        txt=(1-tw)*t+tw*dp
        text_rows.extend(txt); desc_rows.append(desc); dy_rows.append(dy)
        text_raw=torch.stack(text_rows)
        text=unit(text_raw)
        all_desc=torch.cat(desc_rows); all_dy=torch.cat(dy_rows)
        if task==0:
            nbase=len(ids)
            for mode in a.adapter_modes:
                adapter,virtual,hist=train_adapter(groups,unit(txt),mode=mode,
                    epochs=a.adapter_epochs,iterations=a.iterations,hidden=a.hidden,
                    strength=a.strength,lr=a.lr,seed=cfg.SEED,device=device,
                    way=50 if nbase>=100 else 30,shot=3 if nbase>=100 else 5,
                    queries=3 if nbase>=100 else 5,mix=10 if nbase>=100 else 3,
                    pseudo_count=5 if nbase>=100 else 10,
                    virtual_count=cfg.DATASET.NUM_CLASSES-nbase,
                    proto_weight=a.proto_weight,pseudo_weight=a.pseudo_weight,
                    anchor_weight=a.feature_anchor)
                adapters[mode]=adapter; virtuals[mode]=virtual.cpu()
                torch.save(dict(state_dict=adapter.state_dict(),virtual=virtual.cpu(),
                    hidden=a.hidden,strength=a.strength),out/f'adapter_{mode}.pt')
                write_csv(out/f'adapter_{mode}_training.csv',hist)
        z,y=extract_test(runner,clip,task)
        scores={}
        for mode,adapter in adapters.items():
            g=[transform(adapter,x,device) for x in groups]
            q=transform(adapter,z,device)
            if task==0 and not a.no_loop and mode in ('raw','dynamic'):
                for stable in (False,True):
                    name=mode+('_stable' if stable else '_loop')
                    model,hist=train_loop(g,text,a,cfg,device,stable)
                    loops[name]=model
                    torch.save(dict(state_dict=model.state_dict(),max_drift=model.max_drift,
                        hidden=a.hidden,dim=text.shape[-1],max_update=a.max_update),
                        out/f'{name}.pt')
                    write_csv(out/f'{name}_training.csv',hist)
            state=states.setdefault(mode,{})
            make_state(g,task,cfg,state)
            base_score,proto=bimc_scores(q,state,text_raw,all_desc,all_dy,nbase,cfg,device)
            prefix='bimc' if mode=='raw' else 'dpcl_'+mode
            scores[prefix]=base_score
            scores[prefix+'_proto']=proto
            if mode!='raw':
                # Preserve zero-shot semantics: combine adapted visual score with
                # original BiMC, rather than making all predictions rely on adapter.
                scores[prefix+'_rawblend']=(base_score+scores['bimc'])/2
            if mode in virtuals and mode in ('fixed','dynamic'):
                d=virtuals[mode]
                v=torch.stack(state['visual'])
                projected=q@d.T
                k=min(a.virtual_topk,len(d))
                vals,idx=projected.topk(k,dim=-1)
                sparse=torch.zeros_like(projected).scatter(1,idx,vals)
                aux=(sparse@(d@v.T)).softmax(-1)
                scores[prefix+'_virtual']=(1-a.virtual_weight)*base_score+a.virtual_weight*aux
            for suffix in ('loop','stable'):
                name=mode+'_'+suffix
                if name not in loops:
                    continue
                logits,drift=loop_scores(q,state,text,loops[name],nbase,start,task,device)
                prob=logits.softmax(-1)
                scores[prefix+'_'+suffix+'_only']=prob
                scores[prefix+'_'+suffix]=(1-a.loop_weight)*base_score+a.loop_weight*prob
                if mode!='raw':
                    scores[prefix+'_'+suffix+'_rawblend']=(scores[prefix+'_'+suffix]+scores['bimc'])/2
                drifts.append(dict(session=task,experiment=name,mean_drift=drift))
        for name,logits in scores.items():
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite scores '+name)
            m=metrics(logits,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} task={task} acc={m["mean_acc"]:.2f} base={m["base_avg_acc"]:.2f} novel={m["inc_avg_acc"]:.2f}',flush=True)
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'drift.csv',drifts)
        torch.save(states,out/f'stats_session{task}.pt')
        del groups,z,y,scores
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        last=rr[-1]
        summary.append(dict(experiment=name,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],final_novel=last['inc_avg_acc'],
            final_harmonic=last['harmonic_acc'],novel_to_base_pct=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg','--data-cfg',required=True)
    p.add_argument('--train_cfg','--train-cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--output',default='output/dpcl_loop_bimc')
    p.add_argument('--seed',type=int)
    p.add_argument('--gpu')
    p.add_argument('--adapter-modes',nargs='*',choices=['global','proto','fixed','dynamic'],default=['global','proto','fixed','dynamic'])
    p.add_argument('--no-loop',action='store_true')
    for name,val in [('adapter-epochs',30),('loop-epochs',50),('iterations',100),
                     ('hidden',256),('virtual-topk',20)]:
        p.add_argument('--'+name,type=int,default=val)
    for name,val in [('lr',2e-4),('strength',.2),('proto-weight',.5),('pseudo-weight',.1),
                     ('feature-anchor',1.),('max-drift',.35),('max-update',.2),
                     ('loop-weight',.5),('virtual-weight',.1)]:
        p.add_argument('--'+name,type=float,default=val)
    a=p.parse_args()
    if min(a.adapter_epochs,a.loop_epochs,a.iterations,a.hidden,a.virtual_topk,a.lr,a.strength,a.max_update)<=0 or a.hidden%4 or not 0<a.max_drift<2 or not 0<=a.loop_weight<=1 or not 0<=a.virtual_weight<=1 or min(a.proto_weight,a.pseudo_weight,a.feature_anchor)<0:
        p.error('Invalid hyperparameters')
    run(a)
