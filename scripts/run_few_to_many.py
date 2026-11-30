"""Run few-to-many experiments with frozen CLIP and existing FSCIL splits.

All generator updates use training features only. Historical raw examples are
discarded after their session; balanced synthetic banks are used for replay.
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from main import setup_cfg
from utils.util import set_gpu, set_seed
from engine.engine import Runner
from single_flow.distribution_flow import (
    DistributionFlow, base_scale, train_flow, generate, prototype, fit_linear)
from eval_flow_ablation import metrics


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@torch.no_grad()
def extract_train(runner, model, task):
    dm = runner.data_manager
    ids = list(map(int, dm.class_index_in_task[task]))
    names = np.array(dm.class_names)[ids]
    loader = dm.get_dataloader(task, source='train', mode='test', accumulate_past=False)
    z, labels, _ = model.inference_all_img_feature(loader, ids[0])
    z, labels = F.normalize(z.float(),dim=-1).cpu(), labels.cpu()
    text, _ = model.inference_text_feature(names, model.template, ids[0])
    _, _, descriptions = model.inference_all_description_feature(
        names, runner.cfg.DATASET.GPT_PATH, ids[0])
    text = F.normalize(model.fused_text_prototype(text.float(), descriptions.float()),dim=-1).cpu()
    groups = [z[labels==c] for c in ids]
    if sorted(labels.unique().tolist()) != ids or any(len(g)==0 for g in groups):
        raise ValueError('Unexpected training class IDs')
    return ids, groups, text


@torch.no_grad()
def extract_test(runner, model, task):
    zz, yy = [], []
    for batch in runner.data_manager.get_dataloader(task, source='test', mode='test'):
        images, labels = runner.parse_batch(batch)
        zz.append(F.normalize(model.extract_img_feature(images).float(),dim=-1).cpu())
        yy.append(labels.cpu())
    return torch.cat(zz), torch.cat(yy)


def generate_group(flow, group, text, scale, noise, args, device, **kw):
    mu = group.mean(0).to(device)
    return generate(flow, mu, text.to(device), scale, noise.to(device),
                    args.steps, **kw).cpu()


def blend(real, synth, beta):
    return F.normalize((1-beta)*real + beta*synth,dim=-1)


def run(args):
    cfg = setup_cfg(args.data_cfg,args.train_cfg)
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    runner = Runner(cfg)
    clip = runner.model.module if runner.is_distributed else runner.model
    clip.eval().requires_grad_(False)
    device = runner.device
    out = Path(args.output)/cfg.DATASET.NAME.lower()/(
        f'seed_{cfg.SEED}_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'config.yaml').write_text(cfg.dump())
    (out/'args.json').write_text(json.dumps(vars(args),indent=2))
    rng = torch.Generator().manual_seed(cfg.SEED+800)
    all_ids, real_rows, text_rows = [], [], []
    banks = {name: [] for name in ('gaussian','frozen','adapt','guided','guided_refresh')}
    noise_bank = []
    support_bank = []
    rows, diag, quality = [], [], []
    for task in range(runner.data_manager.num_tasks):
        ids, groups, texts = extract_train(runner,clip,task)
        if task and any(len(g)!=args.shot for g in groups):
            raise ValueError('Incremental support count differs from --shot')
        if ids != list(range(len(all_ids),len(all_ids)+len(ids))):
            raise ValueError('Expected contiguous class IDs for evaluator')
        if task == 0:
            nbase = len(ids)
            scale = float(base_scale(groups))
            flow = DistributionFlow(texts.shape[1],args.hidden,args.blocks).to(device)
            history = train_flow(flow,groups,texts,scale,shot=args.shot,
                epochs=args.epochs,iterations=args.iterations,batch=args.batch_size,
                lr=args.lr,seed=cfg.SEED,device=device)
            torch.save(dict(state_dict=flow.state_dict(),scale=scale,dim=texts.shape[1],
                            hidden=args.hidden,blocks=args.blocks,history=history),out/'base_flow.pt')
        all_ids.extend(ids)
        real_rows.extend(prototype(g) for g in groups)
        text_rows.extend(texts)
        real = torch.stack(real_rows)
        text = torch.stack(text_rows)
        # E2: fresh adapter per session, avoiding accumulation of base drift.
        # Uses 4 support + 1 held-out image for 5-shot incremental training.
        adapted = copy.deepcopy(flow)
        if task:
            hist = train_flow(adapted,groups,texts,scale,shot=args.shot,
                epochs=args.adapt_epochs,iterations=args.adapt_iterations,
                batch=args.batch_size,lr=args.adapt_lr,seed=cfg.SEED+task,
                device=device,incremental=True)
            torch.save(dict(adapter=adapted.adapter.detach().cpu(),history=hist),
                       out/f'adapter_session{task}.pt')
        for j,(g,t) in enumerate(zip(groups,texts)):
            noise = torch.randn((args.num_generated,g.shape[1]),generator=rng)
            # Same noise for all generation arms.
            gaussian = F.normalize(g.mean(0)+scale*noise,dim=-1)
            frozen = generate_group(flow,g,t,scale,noise,args,device)
            adapt = generate_group(adapted,g,t,scale,noise,args,device) if task else frozen
            guided = generate_group(flow,g,t,scale,noise,args,device,
                prototypes=real.to(device),label=ids[j],guidance=args.guidance,
                start=args.guidance_start,temperature=args.temperature) if task else frozen
            # Keep only bounded synthetic/representative banks, not old raw images.
            # Base representatives are synthetic too, to respect replay restrictions.
            support_bank.append(g.mean(0,keepdim=True))
            noise_bank.append(noise)
            for name,x in zip(banks,(gaussian,frozen,adapt,guided,guided)):
                if not torch.isfinite(x).all():
                    raise ValueError('Nonfinite generation')
                banks[name].append(x)
                diag.append(dict(session=task,class_id=ids[j],method=name,
                    generated_mean_cos=float(prototype(x)@prototype(g)),
                    generated_variance=float((x-x.mean(0)).square().sum(-1).mean()),
                    support_variance=float((g-g.mean(0)).square().sum(-1).mean())))
        # Refresh only old novel distributions, with unchanged noise and stored means.
        # No old real images or test features are accessed.
        if task:
            for c in range(nbase, len(all_ids)-len(ids)):
                banks['guided_refresh'][c] = generate_group(
                    flow,support_bank[c],text[c],scale,noise_bank[c],args,device,
                    prototypes=real.to(device),label=c,guidance=args.guidance,
                    start=args.guidance_start,temperature=args.temperature)
        # Classifier banks use exact real base means, generated novel means.
        p = {}
        for name, bank in banks.items():
            gen = torch.stack([prototype(g) for g in bank])
            gen[:nbase] = real[:nbase]
            p[name] = gen
        z,y = extract_test(runner,clip,task)
        raw_text = z @ text.T
        raw_visual = z @ real.T
        scores = {'A_text':raw_text,'B_real_visual':raw_visual,
                  'C_real_text':(raw_visual+raw_text)/2}
        for name, proto in p.items():
            fused = blend(real,proto,args.beta)
            scores[name+'_generated'] = z @ proto.T
            scores[name+'_mixed'] = z @ fused.T
            scores[name+'_mixed_text'] = (z@fused.T+raw_text)/2
        # Equal class counts and identical training schedule for all linear heads.
        for name in banks:
            training = [torch.cat([g,s]) for g,s in zip(banks[name],support_bank)]
            w = fit_linear(training,args.linear_epochs,cfg.SEED+task,device).cpu()
            scores[name+'_linear'] = z @ w.T
        w = fit_linear(support_bank,args.linear_epochs,cfg.SEED+task,device).cpu()
        scores['real_mean_linear'] = z @ w.T
        # Offline diagnostics only: no test features enter generation or optimization.
        for c in range(len(all_ids)):
            heldout = z[y==c]
            if not len(heldout):
                continue
            for name, bank in banks.items():
                sample = bank[c]
                # Mean error and dispersion relative to held-out test features.
                for kind, features in [('generated',sample),('heldout',heldout)]:
                    ss = features @ real.T
                    true_score = ss[:,c].clone()
                    ss[:,c] = -torch.inf
                    margin = true_score - ss.max(1).values
                    quality.append(dict(session=task,class_id=c,method=name,kind=kind,
                        mean_cos_to_heldout=float(prototype(features)@prototype(heldout)),
                        variance=float((features-features.mean(0)).square().sum(-1).mean()),
                        mean_margin=float(margin.mean()),conflict_pct=100*float((margin<0).float().mean())))
        for name, logits in scores.items():
            m = metrics(logits,y,nbase,runner.evaluator,task)
            rows.append(dict(experiment=name,session=task,**m))
            print(f'{name} session={task} acc={m["mean_acc"]:.2f} '
                  f'base={m["base_avg_acc"]:.2f} novel={m["inc_avg_acc"]:.2f}',flush=True)
        torch.save(dict(class_ids=all_ids,real=real,text=text,synthetic=banks),
                   out/f'bank_session{task}.pt')
        write_csv(out/'metrics.csv',rows)
        write_csv(out/'generation_diagnostics.csv',diag)
        write_csv(out/'offline_distribution_quality.csv',quality)
        del groups, z, y, scores, adapted
    summary=[]
    for name in dict.fromkeys(r['experiment'] for r in rows):
        rr=[r for r in rows if r['experiment']==name]
        summary.append(dict(experiment=name,average_acc=sum(r['mean_acc'] for r in rr)/len(rr),
                            final_acc=rr[-1]['mean_acc'],final_base=rr[-1]['base_avg_acc'],
                            final_novel=rr[-1]['inc_avg_acc'],final_harmonic=rr[-1]['harmonic_acc']))
    write_csv(out/'summary.csv',summary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Results:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_cfg','--data-cfg',required=True)
    p.add_argument('--train_cfg','--train-cfg',default='configs/trainers/unified_flow_loop8.yaml')
    p.add_argument('--output',default='output/few_to_many_flow')
    for name,default in [('shot',5),('epochs',100),('iterations',120),
                         ('batch-size',64),('hidden',256),('blocks',4),('steps',8),
                         ('num-generated',100),('adapt-epochs',5),('adapt-iterations',20),
                         ('linear-epochs',50)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',2e-4),('adapt-lr',1e-3),('beta',.5),
                         ('guidance',.1),('guidance-start',.5),('temperature',.1)]:
        p.add_argument('--'+name,type=float,default=default)
    args=p.parse_args()
    if min(args.shot,args.epochs,args.iterations,args.batch_size,args.hidden,args.blocks,
           args.steps,args.num_generated,args.adapt_epochs,args.adapt_iterations,args.linear_epochs)<1:
        p.error('Integer parameters must be positive')
    if args.shot<2 or not 0<=args.beta<=1 or not 0<=args.guidance_start<=1 or min(args.lr,args.adapt_lr,args.temperature)<=0 or args.guidance<0:
        p.error('Invalid hyperparameters')
    run(args)
