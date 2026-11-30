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
from single_flow.dpcl_adapter import train_adapter,transform,FeatureAdapter
from single_flow.loop_classifier import train_classifier,initial_weights,LoopClassifier
from single_flow.class_aware_fusion import fuse,candidates,select_fusion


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


def load_local(path,a):
    return torch.load(path,map_location='cpu',weights_only=not a.trusted_checkpoints)


@torch.no_grad()
def validation_episodes(groups,txt,desc,dy,adapter,model,a,cfg,device):
    # Image-disjoint validation when training with --validation-holdout.
    # For old checkpoints these are in-sample base diagnostics, not unseen-class validation.
    rng=torch.Generator().manual_seed(cfg.SEED+1947)
    n=len(groups)
    shot=cfg.DATASET.NUM_INC_SHOT
    episodes=[]
    for _ in range(a.validation_episodes):
        ids=torch.randperm(n,generator=rng)
        k=max(1,round(n*.4))
        nb=n-k
        support=[]; queries=[]; labels=[]
        for i,c in enumerate(ids.tolist()):
            g=groups[c]
            perm=torch.randperm(len(g),generator=rng)
            nq=min(8,len(g)-shot)
            ns=min(128,len(g)-nq) if i<nb else shot
            if nq<1 or ns<1:
                raise ValueError('Insufficient validation images')
            support.append(transform(adapter,g[perm[:ns]],device))
            queries.append(transform(adapter,g[perm[ns:ns+nq]],device))
            labels.extend([i]*nq)
        state={}
        make_state(support[:nb],0,cfg,state)
        make_state(support[nb:],1,cfg,state)
        q=torch.cat(queries)
        tr=txt[ids]
        # Remap descriptions to episodic class order.
        ds=[]; dl=[]
        for i,c in enumerate(ids.tolist()):
            d=desc[dy==c]
            ds.append(d); dl.append(torch.full((len(d),),i,dtype=torch.long))
        p,_=bimc_scores(q,state,tr,torch.cat(ds),torch.cat(dl),nb,cfg,device)
        logits,_=loop_scores(q,state,unit(tr),model,nb,nb,1,device)
        episodes.append((p,logits.softmax(-1),nb,torch.tensor(labels)))
    return episodes


def split_validation(groups,holdout,seed):
    if not holdout:
        return groups,groups
    rng=torch.Generator().manual_seed(seed+817)
    train=[]; val=[]
    for g in groups:
        n=max(14,round(len(g)*holdout))
        if len(g)-n<16:
            raise ValueError('Insufficient images for validation holdout')
        idx=torch.randperm(len(g),generator=rng)
        train.append(g[idx[n:]])
        val.append(g[idx[:n]])
    return train,val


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
    chosen={}; validation_rows=[]
    reuse=Path(a.reuse_run) if a.reuse_run else None
    if reuse:
        if not (reuse/'config.yaml').is_file():
            raise ValueError('Reuse requires the original server run directory with config.yaml and model checkpoints')
        from yacs.config import CfgNode
        old=CfgNode.load_cfg((reuse/'config.yaml').read_text())
        for key in ('DATASET','MODEL','SEED','TRAINER'):
            if old[key]!=cfg[key]:
                raise ValueError('Checkpoint config mismatch: '+key)
        if a.validation_holdout:
            raise ValueError('Old checkpoints cannot retroactively hold out training images')
        if a.strength_grid:
            raise ValueError('Strength grid requires retraining')
    variants=[(m,m,a.strength) for m in a.adapter_modes]
    variants += [('dynamic_s'+str(x).replace('.','p'),'dynamic',x) for x in dict.fromkeys(a.strength_grid) if x!=a.strength or 'dynamic' not in a.adapter_modes]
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
            fit_groups,val_groups=split_validation(groups,a.validation_holdout,cfg.SEED)
            for mode,loss_mode,strength in variants:
                if reuse:
                    ck=load_local(reuse/f'adapter_{mode}.pt',a)
                    adapter=FeatureAdapter(text.shape[-1],ck['hidden'],ck['strength']).to(device)
                    adapter.load_state_dict(ck['state_dict'])
                    adapter.eval().requires_grad_(False)
                    virtual=ck['virtual']
                    hist=[]
                else:
                    adapter,virtual,hist=train_adapter(fit_groups,unit(txt),mode=loss_mode,
                    epochs=a.adapter_epochs,iterations=a.iterations,hidden=a.hidden,
                    strength=strength,lr=a.lr,seed=cfg.SEED,device=device,
                    way=50 if nbase>=100 else 30,shot=3 if nbase>=100 else 5,
                    queries=3 if nbase>=100 else 5,mix=10 if nbase>=100 else 3,
                    pseudo_count=5 if nbase>=100 else 10,
                    virtual_count=cfg.DATASET.NUM_CLASSES-nbase,
                    proto_weight=a.proto_weight,pseudo_weight=a.pseudo_weight,
                    anchor_weight=a.feature_anchor)
                adapters[mode]=adapter; virtuals[mode]=virtual.cpu()
                torch.save(dict(state_dict=adapter.state_dict(),virtual=virtual.cpu(),
                    hidden=adapter.net[0].out_features,strength=adapter.strength),out/f'adapter_{mode}.pt')
                write_csv(out/f'adapter_{mode}_training.csv',hist)
        z,y=extract_test(runner,clip,task)
        scores={}
        for mode,adapter in adapters.items():
            g=[transform(adapter,x,device) for x in groups]
            q=transform(adapter,z,device)
            if task==0 and not a.no_loop and (mode in ('raw','dynamic') or (a.loop_all_strengths and mode.startswith('dynamic_s'))):
                for stable in (False,True):
                    name=mode+('_stable' if stable else '_loop')
                    if reuse:
                        ck=load_local(reuse/f'{name}.pt',a)
                        model=LoopClassifier(ck['dim'],ck['hidden'],4,'shared',4,ck['max_update'],ck['max_drift']).to(device)
                        model.load_state_dict(ck['state_dict'])
                        model.eval().requires_grad_(False)
                        hist=[]
                    else:
                        fit_g=[transform(adapter,x,device) for x in fit_groups]
                        model,hist=train_loop(fit_g,text,a,cfg,device,stable)
                    if a.class_aware:
                        episodes=validation_episodes(val_groups,txt,desc,dy,adapter,model,a,cfg,device)
                        best,vr=select_fusion(episodes)
                        chosen[name]=best
                        validation_rows.extend(dict(model=name,**row) for row in vr)
                        write_csv(out/'fusion_validation.csv',validation_rows)
                        (out/'selected_fusion.json').write_text(json.dumps(dict(selection_scope='heldout_base_images' if a.validation_holdout else 'in_sample_base_diagnostic',selected=chosen),indent=2))
                    loops[name]=model
                    torch.save(dict(state_dict=model.state_dict(),max_drift=model.max_drift,
                        hidden=model.input.out_features,dim=text.shape[-1],max_update=model.max_update),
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
            if mode in virtuals and (mode in ('fixed','dynamic') or mode.startswith('dynamic_s')):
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
                if a.class_aware:
                    best=chosen[name]
                    f=fuse(base_score,prob,nbase,best['base_weight'],best['novel_weight'],preserve_mass=best['preserve_mass'])
                    scores[prefix+'_'+suffix+'_selected']=f
                    if mode!='raw':
                        scores[prefix+'_'+suffix+'_selected_rawblend']=(f+scores['bimc'])/2
                    if a.report_grid:
                        for tag,wb,wn,mass in candidates():
                            scores[prefix+'_'+suffix+'_'+tag]=fuse(base_score,prob,nbase,wb,wn,preserve_mass=mass)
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
            a_base=rr[0]['mean_acc'],a_navg=sum(r['mean_acc'] for r in rr[1:])/max(1,len(rr)-1),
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
    p.add_argument('--loop-all-strengths',action='store_true')
    p.add_argument('--reuse-run')
    p.add_argument('--trusted-checkpoints',action='store_true')
    p.add_argument('--class-aware',action='store_true')
    p.add_argument('--report-grid',action='store_true',help='Exploratory grid, not for test-based parameter selection')
    p.add_argument('--validation-episodes',type=int,default=12)
    p.add_argument('--validation-holdout',type=float,default=0.)
    p.add_argument('--strength-grid',nargs='*',type=float,default=[])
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
    if not 0<=a.validation_holdout<.5 or a.validation_episodes<1 or any(x<=0 for x in a.strength_grid):
        p.error('Invalid validation or strength settings')
    run(a)
