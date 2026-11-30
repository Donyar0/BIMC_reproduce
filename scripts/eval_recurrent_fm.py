"""Inference-only F4 diagnostics. Reuse saved support statistics and weights."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from yacs.config import CfgNode
from utils.util import set_gpu,set_seed
from engine.engine import Runner
from single_flow.classification import extract_test,write_csv,metrics,unit
from single_flow.global_adapter import FeatureAdapter,transform
from single_flow.loop_classifier import initial_weights
from single_flow.recurrent_flow import RecurrentFlow


def load(path, trusted):
    return torch.load(path,map_location='cpu',weights_only=not trusted)


@torch.no_grad()
def run(a):
    source=Path(a.run_dir)
    cfg=CfgNode.load_cfg((source/'config.yaml').read_text())
    cfg.defrost()
    if a.gpu is not None:
        cfg.DEVICE.GPU_ID=a.gpu
    cfg.freeze()
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    runner=Runner(cfg)
    clip=runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device=runner.device
    ck=load(source/'adapter_global.pt',a.trusted_checkpoints)
    fc=load(source/'F4.pt',a.trusted_checkpoints)
    if fc['variant']!='F4':
        raise ValueError('Expected F4 checkpoint')
    model=RecurrentFlow(fc['dim'],fc['hidden'],4,fc['depth'],'F4').to(device)
    model.load_state_dict(fc['state_dict'])
    model.eval().requires_grad_(False)
    adapter=FeatureAdapter(fc['dim'],ck['hidden'],ck['strength']).to(device)
    adapter.load_state_dict(ck['state_dict'])
    adapter.eval().requires_grad_(False)
    out=Path(a.output)/cfg.DATASET.NAME.lower()/('seed_'+str(cfg.SEED)+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    # Reuse the original description extractor, but never re-extract support
    # images or recompute support statistics.
    import numpy as np
    dm=runner.data_manager
    descs=[]; dys=[]; rows=[]; drifts=[]
    old_args=json.loads((source/'args.json').read_text())
    weight=old_args.get('loop_weight',.5)
    nbase=len(dm.class_index_in_task[0])
    for task in range(dm.num_tasks):
        ids=list(map(int,dm.class_index_in_task[task]))
        start=ids[0]
        snap=load(source/f'stats_session{task}.pt',a.trusted_checkpoints)
        state=snap['states']['global']
        raw_state=snap['states']['raw']
        tr=snap['text_raw'].to(device)
        if snap['class_ids']!=list(range(len(tr))) or ids!=list(range(start,len(tr))):
            raise ValueError('Saved class order mismatch')
        names=np.array(dm.class_names)[ids]
        desc,dy,_=clip.inference_all_description_feature(names,cfg.DATASET.GPT_PATH,start)
        descs.append(desc.float().cpu()); dys.append(dy.cpu())
        desc=torch.cat(descs).to(device); dy=torch.cat(dys).to(device)
        z,y=extract_test(runner,clip,task)
        if sorted(y.unique().tolist())!=list(range(len(tr))):
            raise ValueError('Unexpected test label set')
        q=transform(adapter,z,device)
        v=torch.stack(state['raw_visual']).to(device)
        t=unit(tr)
        n=torch.tensor(state['counts'],device=device)
        d=torch.stack(state['disp']).to(device)
        b=torch.arange(len(v),device=device)<nbase
        c=torch.arange(len(v),device=device)>=start if task else torch.zeros_like(b)
        p0=initial_weights(v,t,n)
        cond=(v,t,n,b,c,d)
        # Same Euler horizon [0,1] for all positive step counts.
        paths={0:p0}
        for steps in (1,2,4,8):
            paths[steps]=model(*cond,initial=p0,steps=steps)[-1]
        p4=paths[4]
        # Mask the velocity during every Euler step, not merely the endpoint.
        p=p0.clone()
        for i in range(4):
            p=p+model.velocity(p,i/4,*cond)*(~b)[:,None]/4
        novel=unit(p)
        novel=torch.where(b[:,None],p0,novel)
        assert torch.equal(novel[b],p0[b])
        # Compute BiMC non-prototype components once. Replacing only the
        # cosine probability is algebraically identical to original ensemble.
        from single_flow.classification import bimc_scores
        raw,_=bimc_scores(z,raw_state,tr,desc,dy,nbase,cfg,device)
        base,proto=bimc_scores(q,state,tr,desc,dy,nbase,cfg,device)
        alpha=cfg.DATASET.ENSEMBLE_ALPHA
        pb=unit(cfg.DATASET.BETA*tr+(1-cfg.DATASET.BETA)*torch.stack(state['visual']).to(device))
        def prob(w):
            return (q@w.cpu().T).softmax(-1)
        scores={'R0_global':base,'bimc':raw}
        def record(name,w):
            pp=prob(w)
            scores[name+'_only']=pp
            scores[name]=(1-weight)*base+weight*pp
            scores[name+'_rawblend']=(scores[name]+raw)/2
            dist=(w-p0).norm(dim=-1)
            drifts.append(dict(experiment=name,session=task,mean_drift=float(dist.mean()),
                base_drift=float(dist[b].mean()),novel_drift=float(dist[~b].mean()) if (~b).any() else None))
        for steps,w in paths.items():
            record('steps'+str(steps),w)
        record('novel_only_steps4',novel)
        # D6: transfer the predicted residual to the existing BiMC classifier.
        # Covariance and KNN branches remain unchanged.
        scores['residual_0']=base
        for lam in (.25,.5,1.):
            for name,delta in [('residual',p4-p0),('residual_novel',novel-p0)]:
                newp=unit(pb+lam*delta)
                pp=prob(newp)
                scores[f'{name}_{lam:g}']=base+alpha*(pp-proto)
                scores[f'{name}_{lam:g}_proto_only']=pp
        for name,s in scores.items():
            if not torch.isfinite(s).all():
                raise RuntimeError('Nonfinite scores: '+name)
            m=metrics(s,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} session={task} acc={m["mean_acc"]:.2f} novel={m["inc_avg_acc"]:.2f}',flush=True)
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'drift.csv',drifts)
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        last=rr[-1]
        summary.append(dict(experiment=name,a_base=rr[0]['mean_acc'],
            a_navg=sum(r['mean_acc'] for r in rr[1:])/max(1,len(rr)-1),
            average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],
            final_novel=last['inc_avg_acc'],final_harmonic=last['harmonic_acc'],
            novel_to_base_pct=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    # Compare key controls to saved original run, without silently assuming
    # exact reproducibility of test extraction.
    import csv
    with (source/'summary.csv').open() as f:
        previous={r['experiment']:r for r in csv.DictReader(f)}
    checks=[]
    for name,old_name in [('R0_global','R0_global'),('steps4','F4'),('steps4_only','F4_only'),('steps4_rawblend','F4_rawblend')]:
        current=next(r for r in summary if r['experiment']==name)
        if old_name in previous:
            old=float(previous[old_name]['average_acc'])
            checks.append(dict(experiment=name,original=old,current=current['average_acc'],difference=current['average_acc']-old))
    write_csv(out/'reproduction.csv',checks)
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True)
    p.add_argument('--output',default='output/recurrent_fm_ablation')
    p.add_argument('--gpu')
    p.add_argument('--trusted-checkpoints',action='store_true')
    run(p.parse_args())
