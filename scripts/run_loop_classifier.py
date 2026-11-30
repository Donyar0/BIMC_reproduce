"""Train on base episodes only; frozen classifier updater in incremental sessions."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from main import setup_cfg
from utils.util import set_gpu,set_seed
from engine.engine import Runner
from run_few_to_many import extract_train,extract_test,write_csv
from eval_flow_ablation import metrics
from single_flow.loop_classifier import train_classifier,initial_weights,unit

SPECS={'mlp':('mlp',1,False),'transformer':('single',1,False),
       'loop4':('shared',4,False),'loop4_deep':('shared',4,True),
       'independent4':('independent',4,True)}


def run(a):
    cfg=setup_cfg(a.data_cfg,a.train_cfg)
    cfg.defrost()
    if a.seed is not None:
        cfg.SEED=a.seed
    if a.gpu is not None:
        cfg.DEVICE.GPU_ID=a.gpu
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
    (out/'args.json').write_text(json.dumps(vars(a),indent=2))
    (out/'config.yaml').write_text(cfg.dump())
    visual=[]; texts=[]; counts=[]; dispersion=[]; rows=[]; drift=[]
    models={}
    shot=cfg.DATASET.NUM_INC_SHOT
    if shot<=0:
        raise ValueError('Expected positive incremental shot count')
    for task in range(runner.data_manager.num_tasks):
        ids,groups,text=extract_train(runner,clip,task)
        start=len(visual)
        if ids!=list(range(start,start+len(ids))):
            raise ValueError('Unexpected class ordering')
        if task and any(len(g)!=shot for g in groups):
            raise ValueError('Unexpected novel shot count')
        if task==0:
            nbase=len(ids)
            for name in a.models:
                mode,depth,deep=SPECS[name]
                model,hist=train_classifier(groups,text,mode=mode,depth=depth,
                    deep=deep,epochs=a.epochs,iterations=a.iterations,hidden=a.hidden,
                    heads=a.heads,shot=shot,old_support=a.old_support,queries=a.queries,
                    lr=a.lr,seed=cfg.SEED,device=device,temperature=a.temperature,
                    retention=a.retention,anchor=a.anchor,text_weight=a.text_weight,
                    max_update=a.max_update,min_classes=a.min_classes)
                models[name]=model
                torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                    mode=mode,depth=depth,deep=deep,dim=text.shape[-1],
                    hidden=a.hidden,heads=a.heads,max_update=a.max_update),
                    out/(name+'.pt'))
                write_csv(out/(name+'_training.csv'),hist)
        for g,t in zip(groups,text):
            visual.append(unit(g.mean(0)))
            texts.append(t)
            counts.append(len(g))
            dispersion.append((g-g.mean(0)).square().sum(-1).mean())
        # Retain class statistics only. No historical images or synthetic replay.
        v=torch.stack(visual).to(device)
        t=torch.stack(texts).to(device)
        count=torch.tensor(counts,device=device)
        disp=torch.stack(dispersion).to(device)
        base=torch.arange(len(v),device=device)<nbase
        current=torch.arange(len(v),device=device)>=start if task else torch.zeros_like(base)
        init=initial_weights(v,t,count,a.text_weight)
        z,y=extract_test(runner,clip,task)
        if sorted(y.unique().tolist())!=list(range(len(v))):
            raise ValueError('Test labels do not match accumulated classes')
        raw_visual=z@v.cpu().T
        raw_text=z@t.cpu().T
        raw_fusion=(raw_visual+raw_text)/2
        scores={'raw_visual':raw_visual,'raw_text':raw_text,
                'raw_fusion':raw_fusion,'initial_weights':z@init.cpu().T}
        with torch.no_grad():
            for name,model in models.items():
                # Recompute from immutable original anchors each session, avoiding
                # accumulation of unintended historical classifier drift.
                steps=8 if model.mode=='shared' else model.depth
                path=model(v,t,count,base,current,disp,steps=steps,initial=init)
                selected=(1,2,4,8) if model.mode=='shared' else (model.depth,)
                for k in selected:
                    w=path[k-1]
                    key=f'{name}_step{k}'
                    logits=z@w.cpu().T
                    scores[key]=logits
                    scores[key+'_blend']=(logits+raw_fusion)/2
                    delta=(w-init).norm(dim=-1)
                    drift.append(dict(experiment=key,session=task,
                        base_drift=float(delta[base].mean()),
                        novel_drift=float(delta[~base].mean()) if bool((~base).any()) else 0.,
                        current_drift=float(delta[current].mean()) if bool(current.any()) else 0.))
                if task and model.mode=='shared':
                    k=model.depth
                    w=model(v,t,count,base,current,disp,steps=k,initial=init,
                            freeze_history=True)[-1]
                    scores[f'{name}_step{k}_new_only']=z@w.cpu().T
                # Primary result uses trained depth, not test-selected loop count.
                primary=path[model.depth-1]
                torch.save(dict(class_ids=list(range(len(v))),visual=v.cpu(),text=t.cpu(),
                    weights=primary.cpu(),counts=count.cpu(),dispersion=disp.cpu()),
                    out/f'{name}_session{task}.pt')
        for name,logits in scores.items():
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite scores '+name)
            m=metrics(logits,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} session={task} acc={m["mean_acc"]:.2f} base={m["base_avg_acc"]:.2f} novel={m["inc_avg_acc"]:.2f}',flush=True)
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'drift.csv',drift)
        del groups,z,y,scores
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        last=rr[-1]
        summary.append(dict(experiment=name,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],
            final_novel=last['inc_avg_acc'],final_harmonic=last['harmonic_acc'],
            novel_to_base_pct=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg','--data-cfg',required=True)
    p.add_argument('--train_cfg','--train-cfg',default='configs/trainers/unified_flow_loop8.yaml')
    p.add_argument('--output',default='output/loop_classifier')
    p.add_argument('--seed',type=int)
    p.add_argument('--gpu')
    p.add_argument('--models',nargs='+',choices=list(SPECS),default=list(SPECS))
    for name,default in [('epochs',50),('iterations',100),('hidden',256),('heads',4),
                         ('old-support',128),('queries',8),('min-classes',20)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',2e-4),('temperature',.05),('retention',.2),
                         ('anchor',.5),('text-weight',.5),('max-update',.2)]:
        p.add_argument('--'+name,type=float,default=default)
    a=p.parse_args()
    if min(a.epochs,a.iterations,a.hidden,a.heads,a.old_support,a.queries,a.min_classes,
           a.lr,a.temperature,a.max_update)<=0 or a.hidden%a.heads or not 0<=a.text_weight<=1 or min(a.retention,a.anchor)<0:
        p.error('Invalid settings')
    run(a)
