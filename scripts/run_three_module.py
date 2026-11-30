"""Train recurrent classifier on cached base features, freeze for incremental tasks."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from yacs.config import CfgNode
from main import setup_cfg
from utils.util import set_gpu,set_seed
from engine.engine import Runner
from single_flow.classification import extract,make_state,bimc_scores,loop_scores,unit,extract_test,write_csv,metrics
from single_flow.global_adapter import FeatureAdapter,train_adapter,transform
from single_flow.loop_classifier import train_r1,LoopClassifier
from single_flow.recurrent_flow import train_flow,MODES


def run(a):
    cfg=setup_cfg(a.data_cfg,a.train_cfg)
    cfg.defrost()
    if a.seed is not None:
        cfg.SEED=a.seed
    if a.gpu is not None:
        cfg.DEVICE.GPU_ID=a.gpu
    cfg.TRAINER.BiMC.USING_ENSEMBLE=True
    cfg.freeze()
    reuse=Path(a.adapter_run) if a.adapter_run else None
    if reuse:
        old=CfgNode.load_cfg((reuse/'config.yaml').read_text())
        for key in ('DATASET','MODEL','SEED','TRAINER'):
            if cfg[key]!=old[key]:
                raise ValueError('Adapter configuration mismatch: '+key)
        if not (reuse/'adapter_global.pt').is_file():
            raise FileNotFoundError(reuse/'adapter_global.pt')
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
    models={}; states={'raw':{},'global':{}}
    rows=[]; drifts=[]; texts=[]; descs=[]; dys=[]
    for task in range(runner.data_manager.num_tasks):
        ids,groups,t,dp,desc,dy=extract(runner,clip,task)
        start=len(texts)
        if ids!=list(range(start,start+len(ids))):
            raise ValueError('Unexpected class order')
        if task and any(len(g)!=cfg.DATASET.NUM_INC_SHOT for g in groups):
            raise ValueError('Unexpected incremental shot count')
        tw=cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        txt=(1-tw)*t+tw*dp
        texts.extend(txt)
        descs.append(desc); dys.append(dy)
        tr=torch.stack(texts)
        text=unit(tr)
        if task==0:
            nbase=len(ids)
            if reuse:
                ck=torch.load(reuse/'adapter_global.pt',map_location='cpu',
                              weights_only=not a.trusted_checkpoints)
                adapter=FeatureAdapter(text.shape[-1],ck['hidden'],ck['strength']).to(device)
                adapter.load_state_dict(ck['state_dict'])
                adapter.eval().requires_grad_(False)
                if abs(adapter.strength-a.strength)>1e-8:
                    raise ValueError('Adapter strength differs from requested strength')
            else:
                adapter,hist=train_adapter(groups,text,
                    epochs=a.adapter_epochs,iterations=a.iterations,hidden=a.hidden,
                    strength=a.strength,lr=a.lr,seed=cfg.SEED,device=device,
                    way=50 if nbase>=100 else 30,shot=3 if nbase>=100 else 5,
                    queries=3 if nbase>=100 else 5,virtual_count=cfg.DATASET.NUM_CLASSES-nbase)
                write_csv(out/'adapter_training.csv',hist)
            torch.save(dict(state_dict={k:v.cpu() for k,v in adapter.state_dict().items()},
                hidden=adapter.net[0].out_features,strength=adapter.strength),out/'adapter_global.pt')
        g=[transform(adapter,x,device) for x in groups]
        if task==0:
            if 'R1' in a.variants:
                name='R1'
                a.variants=list(dict.fromkeys(a.variants))
    if a.fm_ce_weight<0:
        p.error('FM CE weight must be nonnegative')
    if a.loop_run:
                    ck=torch.load(Path(a.loop_run)/'R1.pt',map_location='cpu',weights_only=not a.trusted_checkpoints)
                    model=LoopClassifier(ck['dim'],ck['hidden'],4,'shared',ck['depth'],ck['max_update'],None).to(device)
                    model.load_state_dict(ck['state_dict'])
                    model.eval().requires_grad_(False)
                    hist=[]
                else:
                    model,hist=train_r1(g,text,epochs=a.epochs,
                        iterations=a.iterations,hidden=a.hidden,shot=cfg.DATASET.NUM_INC_SHOT,
                        lr=a.lr,seed=cfg.SEED,device=device,depth=a.depth,
                        max_update=a.max_update)
                models[name]=model
                torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                    variant=name,dim=text.shape[-1],hidden=model.input.out_features,depth=model.depth,
                    max_update=model.max_update,max_drift=None),out/f'{name}.pt')
                write_csv(out/f'{name}_training.csv',hist)
            for name in a.variants:
                if name == 'R1':
                    continue
                model,hist=train_flow(g,text,mode=name,epochs=a.epochs,
                    iterations=a.iterations,hidden=a.hidden,shot=cfg.DATASET.NUM_INC_SHOT,
                    lr=a.lr,seed=cfg.SEED,device=device,depth=a.depth,ce_weight=a.fm_ce_weight)
                models[name]=model
                torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                    variant=name,dim=text.shape[-1],hidden=a.hidden,depth=a.depth),
                    out/f'{name}.pt')
                write_csv(out/f'{name}_training.csv',hist)
        make_state(groups,task,cfg,states['raw'])
        make_state(g,task,cfg,states['global'])
        z,y=extract_test(runner,clip,task)
        if sorted(y.unique().tolist())!=list(range(len(text))):
            raise ValueError('Unexpected test label set')
        q=transform(adapter,z,device)
        desc=torch.cat(descs); dy=torch.cat(dys)
        raw,_=bimc_scores(z,states['raw'],tr,desc,dy,nbase,cfg,device)
        base,proto=bimc_scores(q,states['global'],tr,desc,dy,nbase,cfg,device)
        scores={'bimc':raw,'R0_global':base}
        with torch.no_grad():
            for name,model in models.items():
                logits,drift=loop_scores(q,states['global'],text,model,nbase,start,task,device)
                prob=logits.softmax(-1)
                fused=(1-a.loop_weight)*base+a.loop_weight*prob
                if name!='R1':
                    scores[name+'_only']=prob
                scores[name]=fused
                scores[name+'_rawblend']=(fused+raw)/2
                drifts.append(dict(experiment=name,session=task,mean_drift=drift))
        for name,logits in scores.items():
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite scores '+name)
            m=metrics(logits,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} session={task} acc={m["mean_acc"]:.2f} base={m["base_avg_acc"]:.2f} novel={m["inc_avg_acc"]:.2f}',flush=True)
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'drift.csv',drifts)
        torch.save(dict(states=states,text_raw=tr,class_ids=list(range(len(text)))),
                   out/f'stats_session{task}.pt')
        del groups,g,z,q,y,scores
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        last=rr[-1]
        summary.append(dict(experiment=name,
            a_base=rr[0]['mean_acc'],
            a_navg=sum(r['mean_acc'] for r in rr[1:])/max(1,len(rr)-1),
            average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
            final_acc=last['mean_acc'],final_base=last['base_avg_acc'],
            final_novel=last['inc_avg_acc'],final_harmonic=last['harmonic_acc'],
            novel_to_base_pct=last['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg','--data-cfg',required=True)
    p.add_argument('--train_cfg','--train-cfg',default='configs/trainers/bimc.yaml')
    p.add_argument('--output',default='output/three_module')
    p.add_argument('--adapter-run')
    p.add_argument('--trusted-checkpoints',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('--gpu')
    p.add_argument('--variants',nargs='+',choices=['R1',*MODES],default=['R1'],
                   help='R1 original Loop; F2 regression; F3 MLP-FM; F4 attention-FM; F5 attention-FM+CE')
    p.add_argument('--fm-ce-weight',type=float,default=.1)
    p.add_argument('--loop-run',help='Original R1 run directory; uses matching adapter from the same run')
    for name,val in [('epochs',50),('adapter-epochs',30),('iterations',100),
                     ('hidden',256),('depth',4)]:
        p.add_argument('--'+name,type=int,default=val)
    for name,val in [('lr',2e-4),('strength',.2),('max-update',.2),('loop-weight',.5)]:
        p.add_argument('--'+name,type=float,default=val)
    a=p.parse_args()
    if min(a.epochs,a.adapter_epochs,a.iterations,a.hidden,a.depth,a.lr,a.strength,a.max_update)<=0 or a.hidden%4 or not 0<=a.loop_weight<=1:
        p.error('Invalid settings')
    if a.loop_run:
        if a.adapter_run and Path(a.adapter_run).resolve()!=Path(a.loop_run).resolve():
            p.error('R1 reuse requires its original matching adapter')
        a.adapter_run=a.loop_run
    run(a)
