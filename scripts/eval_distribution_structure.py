"""Reuse few-to-many checkpoints and banks; no generator retraining.

Training features are re-extracted with the original seed and split. Test features
are used strictly for evaluation. All arms share identical base replay.
"""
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
from eval_flow_ablation import metrics
from single_flow.distribution_flow import fit_linear
from single_flow.distribution_diagnostics import (
    covariance,regularize,gaussian_residual,recenter,bimc_center,related_cov,
    maha_scores,quality,post_guidance)


def load(path, trusted=False):
    # Only opt out of restricted unpickling for locally produced, trusted files.
    return torch.load(path, map_location='cpu', weights_only=not trusted)


def discover(path):
    path=Path(path).expanduser()
    if (path/'base_flow.pt').is_file():
        return path
    runs=[p.parent for p in path.rglob('base_flow.pt') if (p.parent/'summary.json').is_file()]
    if not runs:
        raise ValueError('No completed run found')
    return max(runs,key=lambda p:p.stat().st_mtime)


def run(args):
    run=discover(args.run_dir)
    cfg=CfgNode()
    extend_cfg(cfg)
    cfg.merge_from_file(str(run/'config.yaml'))
    if args.gpu is not None:
        cfg.DEVICE.GPU_ID=args.gpu
    if args.data_root:
        cfg.DATASET.ROOT=args.data_root
    cfg.freeze()
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    runner=Runner(cfg)
    clip=runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device=runner.device
    ck=load(run/'base_flow.pt', trusted=args.trusted_checkpoints)
    settings=json.loads((run/'args.json').read_text())
    rng=torch.Generator().manual_seed(cfg.SEED+800)
    drng=torch.Generator().manual_seed(cfg.SEED+901)
    directions=F.normalize(torch.randn(ck['dim'],args.projections,generator=drng),dim=0)
    out=run/('structure_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    (out/'args.json').write_text(json.dumps(dict(vars(args),source_run=str(run),source_settings=settings),indent=2))
    names=('E1_iso','E2_shared','E3_related','E4_shrink','E5_fm',
           'E6_fm_recenter','E7_fm_bimc_center','E8_fm_center_iso',
           'E9_guided','E10_post_guided','E11_guided_recenter')
    banks={name:[] for name in names}
    real_means=[]; text_rows=[]; real_covs=[]; representatives=[]
    rows=[]; diagnostics=[]; spectra=[]; checks=[]
    scale=ck['scale']**2
    n=settings['num_generated']
    for task in range(runner.data_manager.num_tasks):
        ids,groups,text=extract_train(runner,clip,task)
        saved=load(run/f'bank_session{task}.pt', trusted=args.trusted_checkpoints)
        offset=len(real_means)
        if ids!=list(range(offset,offset+len(ids))) or saved['class_ids']!=list(range(offset+len(ids))):
            raise ValueError('Class order mismatch')
        mu=torch.stack([g.mean(0) for g in groups])
        if not torch.allclose(F.normalize(mu,dim=-1),saved['real'][ids],atol=2e-4,rtol=1e-4):
            raise ValueError('Support features differ from original run; check seed, dataset and splits')
        if not torch.allclose(text,saved['text'][ids],atol=2e-4,rtol=1e-4):
            raise ValueError('Text features differ from original run')
        real_means.extend(mu); text_rows.extend(text)
        real_covs.extend(covariance(g) for g in groups)
        if task==0:
            nbase=len(ids)
            base_mu=mu
            base_cov=torch.stack(real_covs)
            # Pooled within-class covariance, not BiMC's across-session covariance.
            shared=base_cov.mean(0)
        real=torch.stack(real_means)
        text_all=torch.stack(text_rows)
        for j,(c,g) in enumerate(zip(ids,groups)):
            noise=torch.randn(n,ck['dim'],generator=rng)
            # Same base replay features across every arm.
            if task==0:
                idx=torch.randperm(len(g),generator=drng)[:min(n,len(g))]
                common=g[idx].clone()
                representatives.append(g.mean(0,keepdim=True))
                for bank in banks.values():
                    bank.append(common)
                continue
            if len(g)!=settings['shot']:
                raise ValueError('Unexpected support count')
            m=mu[j]
            representatives.append(g.clone())
            iso=noise*scale**.5
            fm=saved['synthetic']['frozen'][c].float()
            guided=saved['synthetic']['guided'][c].float()
            if fm.shape!=noise.shape:
                raise ValueError('Saved generated count mismatch')
            bc=bimc_center(m,base_mu)
            rel=related_cov(m,base_mu,base_cov)
            # Work on raw Euclidean translated vectors for covariance comparisons.
            # Normalize only for cosine/linear classification.
            arms=[recenter(iso,m), recenter(gaussian_residual(noise,shared),m),
                  recenter(gaussian_residual(noise,rel),m),
                  recenter(gaussian_residual(noise,regularize(real_covs[c],args.shrink,scale)),m),
                  fm,recenter(fm,m),recenter(fm,bc),recenter(iso,fm.mean(0)),
                  guided,post_guidance(fm.to(device),F.normalize(real,dim=-1).to(device),
                     c,settings['guidance']*(1-settings['guidance_start']),
                     max(1,round(settings['steps']*(1-settings['guidance_start']))),
                     settings['temperature']).cpu(),recenter(guided,m)]
            for name,x in zip(names,arms):
                if not torch.isfinite(x).all():
                    raise ValueError('Nonfinite arm '+name)
                banks[name].append(x)
            checks.append(dict(session=task,class_id=c,
                recenter_mean_error=float((banks['E6_fm_recenter'][-1].mean(0)-m).norm()),
                recenter_cov_error=float((covariance(fm)-covariance(banks['E6_fm_recenter'][-1])).norm())))
        z,y=extract_test(runner,clip,task)
        # BiMC-style global covariance: session covariances weighted by class count.
        session_cov=covariance(torch.cat(groups))
        global_cov=session_cov if task==0 else (offset*global_cov+len(ids)*session_cov)/len(real)
        zdev=z.to(device)
        real_norm=F.normalize(real,dim=-1)
        raw_text=z@text_all.T
        # Baseline using true observed features, no synthetic data.
        # Base replay is identical bounded subset in every linear head.
        common_train=banks['E1_iso'][:nbase]+representatives[nbase:]
        heads={'real_support':common_train}
        scores={'real_cosine':z@real_norm.T,'text':raw_text,
                'real_text':(z@real_norm.T+raw_text)/2}
        real_cov=torch.stack(real_covs)
        scores['shared_maha']=maha_scores(zdev,real.to(device),
            shared.expand(len(real),-1,-1).to(device),args.shrink,scale).cpu()
        scores['global_session_maha']=maha_scores(zdev,real.to(device),
            global_cov.expand(len(real),-1,-1).to(device),args.shrink,scale).cpu()
        scores['class_shrink_maha']=maha_scores(zdev,real.to(device),
            real_cov.to(device),args.shrink,scale).cpu()
        centers=real.clone()
        for c in range(nbase,len(real)):
            centers[c]=bimc_center(real[c],base_mu)
        scores['bimc_center_cosine']=z@F.normalize(centers,dim=-1).T
        scores['bimc_center_text']=(scores['bimc_center_cosine']+raw_text)/2
        # HyCal-inspired visual-only hybrid: not the full paper's fused embedding.
        cos=z@real_norm.T
        md=scores['class_shrink_maha']
        md=(md-md.min(1,keepdim=True).values)/(md.max(1,keepdim=True).values-md.min(1,keepdim=True).values).clamp_min(1e-8)
        counts=torch.tensor([len(g) for g in groups],dtype=torch.float32)
        sample_counts=counts if task==0 else torch.cat([sample_counts,counts])
        w=torch.sigmoid((sample_counts-args.hybrid_threshold)/args.hybrid_scale)
        scores['hybrid_visual_shrink']=w*md+(1-w)*(cos+1)/2
        for name,bank in banks.items():
            if task==0:
                continue
            means=torch.stack([x.mean(0) for x in bank])
            means[:nbase]=real[:nbase]
            # Exact common means for E1-E4/E6; covariance effects via linear and Maha.
            cosine=z@F.normalize(means,dim=-1).T
            scores[name+'_cosine']=cosine
            scores[name+'_text']=(cosine+raw_text)/2
            covs=torch.stack([covariance(x) for x in bank])
            covs[:nbase]=real_cov[:nbase]
            scores[name+'_maha']=maha_scores(zdev,means.to(device),
                covs.to(device),args.shrink,scale).cpu()
            heads[name]=[F.normalize(x,dim=-1) for x in bank[:nbase]]+[
                F.normalize(torch.cat([x,s]),dim=-1)
                for x,s in zip(bank[nbase:],representatives[nbase:])]
            # Offline quality: compare equal-size samples, same held-out rows per arm.
            for c in range(nbase,len(real)):
                held=z[y==c]
                count=min(len(held),len(bank[c]),args.quality_samples)
                if count<2:
                    continue
                x=bank[c][:count].to(device)
                yy=held[:count].to(device)
                q=quality(x,yy,directions.to(device),args.bandwidth)
                norm=F.normalize(x,dim=-1)
                logits=norm@real_norm.to(device).T
                true=logits[:,c].clone()
                logits[:,c]=-torch.inf
                margin=true-logits.max(1).values
                diagnostics.append(dict(session=task,class_id=c,experiment=name,
                    samples=count,margin=float(margin.mean()),
                    conflict_pct=100*float((margin<0).float().mean()),**q))
                # Spectra on matched-count samples, descending eigenvalues.
                if task==runner.data_manager.num_tasks-1:
                    eig=torch.linalg.eigvalsh(covariance(x)).flip(0).clamp_min(0).cpu()
                    ref=torch.linalg.eigvalsh(covariance(yy)).flip(0).clamp_min(0).cpu()
                    spectra.extend(dict(class_id=c,experiment=name,index=i,
                        generated=float(a),heldout=float(b)) for i,(a,b) in enumerate(zip(eig,ref)))
        for name,head in heads.items():
            w=fit_linear(head,args.linear_epochs,cfg.SEED+task,device).cpu()
            scores[name+'_linear']=z@w.T
        if task==0:
            # Same base classifier for every arm; no novel distribution exists yet.
            for name in names:
                for suffix,key in [('cosine','real_cosine'),('text','real_text'),
                                   ('maha','class_shrink_maha'),('linear','real_support_linear')]:
                    scores[name+'_'+suffix]=scores[key]
        for name,logits in scores.items():
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite scores '+name)
            rows.append(dict(experiment=name,session=task,**metrics(logits,y,nbase,runner.evaluator,task)))
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'distribution_quality.csv',diagnostics)
        write_csv(out/'spectra.csv',spectra)
        write_csv(out/'checks.csv',checks)
        print(f'Session {task} completed: {len(scores)} classifiers',flush=True)
        del groups,z,y,zdev,scores,heads
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        summary.append(dict(experiment=name,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
                            final_acc=rr[-1]['mean_acc'],final_base=rr[-1]['base_avg_acc'],
                            final_novel=rr[-1]['inc_avg_acc'],final_harmonic=rr[-1]['harmonic_acc'],
                            novel_to_base_pct=rr[-1]['novel_to_base_pct']))
    write_csv(out/'summary.csv',summary)
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True)
    p.add_argument('--trusted-checkpoints', action='store_true',
                   help='Allow unrestricted pickle loading of trusted local checkpoints only')
    p.add_argument('--gpu')
    p.add_argument('--data-root')
    p.add_argument('--shrink',type=float,default=.5)
    p.add_argument('--linear-epochs',type=int,default=50)
    p.add_argument('--projections',type=int,default=64)
    p.add_argument('--quality-samples',type=int,default=100)
    p.add_argument('--bandwidth',type=float,default=.5)
    p.add_argument('--hybrid-threshold',type=float,default=10.)
    p.add_argument('--hybrid-scale',type=float,default=5.)
    a=p.parse_args()
    if not 0<a.shrink<=1 or min(a.linear_epochs,a.projections,a.quality_samples,a.bandwidth,a.hybrid_scale)<=0:
        p.error('Invalid diagnostic settings')
    run(a)
