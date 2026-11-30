"""Train structured residual flows and compare matched statistical baselines."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from yacs.config import CfgNode
from main import extend_cfg
from utils.util import set_gpu,set_seed
from engine.engine import Runner
from run_few_to_many import extract_train,extract_test,write_csv
from eval_distribution_structure import discover,load
from eval_flow_ablation import metrics
from single_flow.distribution_flow import fit_linear
from single_flow.distribution_diagnostics import quality,bimc_center,covariance
from single_flow.structured_residual_flow import PriorBank,train_transport,transport,anchored

SPECS={'F1_iso_absolute':('iso','absolute'),
       'F2_iso_residual':('iso','residual'),
       'F3_shared_residual':('shared','residual'),
       'F4_related_residual':('related','residual'),
       'F6_related_mlp':('related','mlp')}
PRIORS={'F0_iso_prior':'iso','F0_shared_prior':'shared','F5_related_prior':'related'}


def run(a):
    previous=discover(a.run_dir)
    cfg=CfgNode()
    extend_cfg(cfg)
    cfg.merge_from_file(str(previous/'config.yaml'))
    if a.gpu is not None:
        cfg.DEVICE.GPU_ID=a.gpu
    cfg.freeze()
    settings=json.loads((previous/'args.json').read_text())
    shot=settings['shot']
    n=a.num_generated or settings['num_generated']
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    runner=Runner(cfg)
    clip=runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device=runner.device
    out=previous/('structured_residual_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'args.json').write_text(json.dumps(dict(vars(a),source_run=str(previous),shot=shot,num_generated=n,seed=cfg.SEED),indent=2))
    (out/'config.yaml').write_text(cfg.dump())
    rng=torch.Generator().manual_seed(cfg.SEED+800)
    drng=torch.Generator().manual_seed(cfg.SEED+901)
    names=list(SPECS)+list(PRIORS)+['old_fm']
    # Both anchors for every residual source, plus F1's original unanchored output.
    arms=[name+'_'+center for name in names for center in ('few','bimc')]
    arms+=['F1_iso_absolute_raw','old_fm_raw']
    banks={name:[] for name in arms}
    real_means=[]; text_rows=[]; supports=[]
    rows=[]; diagnostics=[]; checks=[]; dynamics=[]
    models={}
    for task in range(runner.data_manager.num_tasks):
        ids,groups,text=extract_train(runner,clip,task)
        saved=load(previous/f'bank_session{task}.pt',trusted=a.trusted_checkpoints)
        offset=len(real_means)
        if ids!=list(range(offset,offset+len(ids))) or saved['class_ids']!=list(range(offset+len(ids))):
            raise ValueError('Class order mismatch')
        mu=torch.stack([g.mean(0) for g in groups])
        if not torch.allclose(F.normalize(mu,dim=-1),saved['real'][ids],atol=2e-4,rtol=1e-4):
            raise ValueError('Support split mismatch')
        if not torch.allclose(text,saved['text'][ids],atol=2e-4,rtol=1e-4):
            raise ValueError('Text feature mismatch')
        if task==0:
            nbase=len(ids)
            base_mu=mu.clone()
            prior=PriorBank(groups,text,a.prior_ridge,a.tau)
            directions=F.normalize(torch.randn(prior.dim,a.projections,generator=drng),dim=0).to(device)
            for name,(mode,obj) in SPECS.items():
                model,hist=train_transport(groups,text,prior,mode,obj,
                    shot=shot,epochs=a.epochs,iterations=a.iterations,batch=a.batch_size,
                    hidden=a.hidden,blocks=a.blocks,lr=a.lr,seed=cfg.SEED,
                    device=device)
                models[name]=model
                torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                    mode=mode,objective=obj,dim=prior.dim,hidden=a.hidden,blocks=a.blocks,
                    history=hist),out/(name+'.pt'))
                write_csv(out/(name+'_training.csv'),hist)
            torch.save(dict(covs=prior.covs,text=prior.text,scale=prior.scale,
                ridge=prior.ridge,tau=prior.tau),out/'prior_bank.pt')
        real_means.extend(mu)
        text_rows.extend(text)
        real=torch.stack(real_means)
        texts=torch.stack(text_rows)
        for j,(c,g) in enumerate(zip(ids,groups)):
            noise=torch.randn(n,prior.dim,generator=rng)
            if task==0:
                idx=torch.randperm(len(g),generator=drng)[:min(n,len(g))]
                common=g[idx].clone()
                for bank in banks.values():
                    bank.append(common)
                supports.append(g.mean(0,keepdim=True))
                continue
            if len(g)!=shot:
                raise ValueError('Unexpected shot count')
            supports.append(g.clone())
            few=mu[j]
            bc=bimc_center(few,base_mu)
            initial={mode:(noise@prior.factor(mode,text[j]).T).to(device)
                     for mode in ('iso','shared','related')}
            raw={name:initial[mode].cpu() for name,mode in PRIORS.items()}
            for name,(mode,obj) in SPECS.items():
                result,path=transport(models[name],initial[mode],few.to(device),
                    text[j].to(device),obj,a.steps,return_path=True)
                raw[name]=result.cpu()
                for step,x in enumerate(path):
                    cov=covariance(x)
                    e=torch.linalg.eigvalsh(cov).clamp_min(0)
                    p=e/e.sum().clamp_min(1e-12)
                    dynamics.append(dict(session=task,class_id=c,experiment=name,
                        step=step,time=step/max(1,len(path)-1),variance=float(e.sum()),
                        effective_rank=float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum())),
                        mean_norm=float(x.mean(0).norm())))
            old=saved['synthetic']['frozen'][c].float()
            if len(old)!=n:
                raise ValueError('Use original num_generated to match saved FM samples')
            raw['old_fm']=old
            for name,x in raw.items():
                for tag,center in [('few',few),('bimc',bc)]:
                    adjusted=anchored(x,center)
                    banks[name+'_'+tag].append(adjusted)
                    checks.append(dict(session=task,class_id=c,experiment=name+'_'+tag,
                        center_error=float((adjusted.mean(0)-center).norm()),
                        covariance_change=float((covariance(adjusted)-covariance(x)).norm())))
            banks['F1_iso_absolute_raw'].append(raw['F1_iso_absolute'])
            banks['old_fm_raw'].append(old)
        z,y=extract_test(runner,clip,task)
        raw_text=z@texts.T
        real_cos=z@F.normalize(real,dim=-1).T
        bc_all=real.clone()
        for c in range(nbase,len(real)):
            bc_all[c]=bimc_center(real[c],base_mu)
        bc_cos=z@F.normalize(bc_all,dim=-1).T
        scores={'real_cosine':real_cos,'real_text':(real_cos+raw_text)/2,
                'bimc_center_cosine':bc_cos,'bimc_center_text':(bc_cos+raw_text)/2,
                'text':raw_text}
        common=banks[arms[0]][:nbase]
        w=fit_linear(common+supports[nbase:],a.linear_epochs,cfg.SEED+task,device).cpu()
        scores['real_support_linear']=z@w.T
        for name,bank in banks.items():
            if task==0:
                scores[name+'_cosine']=real_cos
                scores[name+'_text']=scores['real_text']
                scores[name+'_linear']=scores['real_support_linear']
                continue
            means=torch.stack([x.mean(0) for x in bank])
            means[:nbase]=real[:nbase]
            cosine=z@F.normalize(means,dim=-1).T
            scores[name+'_cosine']=cosine
            scores[name+'_text']=(cosine+raw_text)/2
            # Retain identical real support and common base replay across arms.
            train=common+[F.normalize(torch.cat([x,s]),dim=-1)
                          for x,s in zip(bank[nbase:],supports[nbase:])]
            w=fit_linear(train,a.linear_epochs,cfg.SEED+task,device).cpu()
            scores[name+'_linear']=z@w.T
            if not a.all_session_quality and task!=runner.data_manager.num_tasks-1:
                continue
            for c in range(nbase,len(real)):
                held=z[y==c]
                count=min(len(held),len(bank[c]),a.quality_samples)
                if count<2:
                    continue
                # Same row count and ordering for each method.
                x=bank[c][:count].to(device)
                target=held[:count].to(device)
                for space in ('raw','unit'):
                    xx=F.normalize(x,dim=-1) if space=='unit' else x
                    q=quality(xx,target,directions,a.bandwidth)
                    diagnostics.append(dict(session=task,class_id=c,experiment=name,
                        space=space,samples=count,**q))
        for name,logits in scores.items():
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite scores '+name)
            m=metrics(logits,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} session={task} acc={m["mean_acc"]:.2f}',flush=True)
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'distribution_quality.csv',diagnostics)
        write_csv(out/'transport_dynamics.csv',dynamics)
        write_csv(out/'checks.csv',checks)
        torch.save(dict(class_ids=list(range(len(real))),real=real,text=texts,
            synthetic=banks),out/f'bank_session{task}.pt')
        del groups,z,y,scores,saved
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
    p.add_argument('--run-dir',required=True)
    p.add_argument('--trusted-checkpoints',action='store_true')
    p.add_argument('--gpu')
    p.add_argument('--num-generated',type=int,default=0)
    p.add_argument('--all-session-quality',action='store_true')
    for name,default in [('epochs',100),('iterations',120),('batch-size',64),
                         ('hidden',256),('blocks',4),('steps',8),('linear-epochs',50),
                         ('quality-samples',100),('projections',64)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',2e-4),('prior-ridge',.01),('tau',16.),('bandwidth',.5)]:
        p.add_argument('--'+name,type=float,default=default)
    a=p.parse_args()
    if min(a.epochs,a.iterations,a.batch_size,a.hidden,a.blocks,a.steps,a.linear_epochs,
           a.quality_samples,a.projections,a.lr,a.bandwidth,a.tau)<=0 or not 0<a.prior_ridge<=1:
        p.error('Invalid experiment parameters')
    run(a)
