"""Shared feature extraction, class statistics, and classification scores."""
import csv
import numpy as np
import torch
import torch.nn.functional as F
from single_flow.loop_classifier import initial_weights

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


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@torch.no_grad()
def extract_test(runner, model, task):
    zz, yy = [], []
    for batch in runner.data_manager.get_dataloader(task, source='test', mode='test'):
        images, labels = runner.parse_batch(batch)
        zz.append(F.normalize(model.extract_img_feature(images).float(),dim=-1).cpu())
        yy.append(labels.cpu())
    return torch.cat(zz), torch.cat(yy)


def pct(n, d):
    return round(100.0 * int(n) / int(d), 4) if d else None


def metrics(logits, targets, nbase, evaluator, task):
    pred = logits.argmax(-1)
    novel = targets >= nbase
    base = ~novel
    pred_base = pred < nbase
    correct = pred == targets
    acc = evaluator.calc_accuracy(logits, targets, task)
    nb, nn = int(base.sum()), int(novel.sum())
    n2b = int((novel & pred_base).sum())
    b2n = int((base & ~pred_base).sum())
    novel_margin = None
    if nn:
        novel_margin = float((logits[novel, nbase:].max(1).values -
                              logits[novel, :nbase].max(1).values).mean())
    return dict(**acc, base_micro_acc=pct((correct & base).sum(), nb),
                novel_micro_acc=pct((correct & novel).sum(), nn),
                num_base_test=nb, num_novel_test=nn,
                novel_to_base_count=n2b, novel_to_base_pct=pct(n2b, nn),
                base_to_novel_count=b2n, base_to_novel_pct=pct(b2n, nb),
                predicted_base_pct=pct(pred_base.sum(), len(targets)),
                novel_best_score_margin=novel_margin)


