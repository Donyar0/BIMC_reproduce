"""CIFAR100 full-shot attribute foundation: E0--E3 x text/visual.
Place in BiMC/scripts; reuses eval_clip_failure.py feature cache.
SpLiCE objective ||x-wD||^2 + lambda*||w||_1, w>=0.
No FSCIL, training, fusion, or test-based model selection.
"""
import argparse
import csv
import hashlib
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

UPSTREAM = 'https://raw.githubusercontent.com/AI4LIFE-GROUP/SpLiCE/main/data/'


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(n).all() or (n <= 1e-12).any():
        raise ValueError('Nonfinite or zero norm; check dictionary/penalty before interpreting results')
    return x / n


def get_asset(root, relative):
    p = root / relative
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + '.tmp')
        urllib.request.urlretrieve(UPSTREAM + relative, tmp)
        tmp.replace(p)
    return p


def gap(x, w, D, penalty):
    # 1/2 residual squared + penalty/2 * l1; nonnegative LASSO dual.
    alpha = penalty / 2
    r = x - w @ D
    scale = ((r @ D.T).amax(1, keepdim=True) / alpha).clamp_min(1)
    u = r / scale
    primal = 0.5 * r.square().sum(1) + alpha * w.sum(1)
    dual = (x*u).sum(1) - 0.5*u.square().sum(1)
    return ((primal - dual).clamp_min(0) / primal.clamp_min(1e-12))


@torch.inference_mode()
def fista(x, D, penalty, L, max_iter, tol):
    w = torch.zeros((len(x), len(D)), device=x.device, dtype=x.dtype)
    y = w.clone()
    t = 1.
    for i in range(1, max_iter + 1):
        new = (y - ((y @ D - x) @ D.T + penalty / 2) / L).clamp_min_(0)
        nt = (1 + (1 + 4*t*t)**0.5) / 2
        y = new + ((t-1)/nt)*(new-w)
        w, t = new, nt
        if i % 25 == 0 or i == max_iter:
            g = gap(x, w, D, penalty)
            if float(g.max()) <= tol:
                break
    return w, g, i


@torch.inference_mode()
def dictionary(cfg, args, cache):
    from models.bimc import load_clip_to_cpu
    import models.clip.clip as clip
    vocab_path = get_asset(cache, 'vocab/laion.txt')
    words = [line.strip() for line in vocab_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    words = words[-args.vocab_size:]
    if len(words) != args.vocab_size:
        raise ValueError('Vocabulary has fewer entries than requested')
    # Key includes exact words, backbone and preprocessing version.
    key = hashlib.sha256(('ViT-B/16-fp32-v1\n'+'\n'.join(words)).encode()).hexdigest()[:16]
    p = cache / ('dictionary_'+key+'.npz')
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            D, mu_t = z['D'], z['mu_t']
    else:
        model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)
        chunks = []
        for i in range(0, len(words), args.batch):
            tokens = clip.tokenize(words[i:i+args.batch]).to(args.device)
            chunks.append(F.normalize(model.encode_text(tokens).float(), dim=1).cpu().numpy())
        raw = np.concatenate(chunks)
        mu_t = raw.mean(axis=0)
        D = unit(raw-mu_t).astype(np.float32)
        np.savez(p, D=D, mu_t=mu_t)
        del model
    mean_file = get_asset(cache, 'means/clip_ViT-B-16_image.pt')
    mu_i = torch.load(mean_file, map_location='cpu', weights_only=True).float().reshape(-1).numpy()
    if mu_i.shape != mu_t.shape or not np.isfinite(mu_i).all():
        raise ValueError('Official image mean mismatch')
    return D, mu_i, mu_t, words


def mean_bank(x, labels, classes):
    counts = np.bincount(labels, minlength=classes)
    if (counts == 0).any():
        raise ValueError('Missing train class')
    if sp.issparse(x):
        A = sp.csr_matrix((1./counts[labels], (labels, np.arange(len(labels)))), shape=(classes, len(labels)), dtype=np.float32)
        return (A@x).toarray()
    return np.stack([x[labels == c].mean(axis=0) for c in range(classes)])


def decompose(x, D, args, folder, name):
    """Cache raw coefficients in sparse batches, with solver convergence records."""
    folder.mkdir(parents=True, exist_ok=True)
    dt = torch.as_tensor(D, device=args.device)
    # Lipschitz constant of gradient of half-squared residual, using dxd Gram.
    L = float(torch.linalg.eigvalsh(dt.T@dt).max()) * 1.001
    parts, gs, iters = [], [], []
    for i in range(0, len(x), args.decomp_batch):
        stem = folder / f'{name}_{i:07d}'
        p, q = stem.with_suffix('.npz'), stem.with_suffix('.json')
        xx = torch.as_tensor(x[i:i+args.decomp_batch], device=args.device)
        if p.exists() and q.exists():
            w = sp.load_npz(p)
            info = json.loads(q.read_text())
            if w.shape != (len(xx), len(D)) or len(info['gap']) != len(xx):
                raise ValueError(f'Corrupt cached decomposition: {p}')
        else:
            if args.solver == 'lasso':
                from sklearn.linear_model import Lasso
                clf = Lasso(alpha=args.penalty/(2*D.shape[1]), fit_intercept=False,
                            positive=True, max_iter=10000, tol=1e-6)
                design = np.asfortranarray(D.T)
                rows, n_iter = [], []
                for row in xx.cpu().numpy():
                    clf.fit(design, row)
                    rows.append(clf.coef_.copy())
                    n_iter.append(int(clf.n_iter_))
                wt = torch.as_tensor(np.stack(rows), device=args.device)
                gg = gap(xx, wt, dt, args.penalty)
                n = max(n_iter)
            else:
                wt, gg, n = fista(xx, dt, args.penalty, L, args.max_iter, args.tol)
            w = sp.csr_matrix(wt.cpu().numpy())
            info = {'gap':gg.cpu().tolist(), 'iterations':int(n)}
            tmp = stem.with_suffix('.tmp.npz')
            sp.save_npz(tmp, w)
            tmp.replace(p)
            q.write_text(json.dumps(info))
        parts.append(w)
        gs.extend(info['gap']); iters.append(info['iterations'])
        if i == 0 or (i//args.decomp_batch)%10 == 0 or i+args.decomp_batch >= len(x):
            print(f'{name}: {min(i+len(xx),len(x))}/{len(x)}; batch gap max={max(info["gap"]):.5f}', flush=True)
    return sp.vstack(parts, format='csr'), np.asarray(gs), iters


def normalize_coeff(w, D, allow_zero_train=False):
    """Only all-zero TRAIN sample coefficients may have zero contribution.
    Nonfinite values, nonzero coefficient cancellation, zero test/text rows,
    and zero class prototypes remain errors. Never change the sparse solution.
    """
    r = np.asarray(w @ D)
    n = np.linalg.norm(r, axis=1)
    values = w.data if sp.issparse(w) else w
    if not np.isfinite(values).all() or not np.isfinite(n).all():
        raise ValueError('Nonfinite attribute coefficients or reconstruction')
    if sp.issparse(w):
        zero_coeff = np.asarray(w.getnnz(axis=1) == 0).ravel()
    else:
        zero_coeff = np.all(w == 0, axis=1)
    invalid = n <= 1e-12
    if invalid.any() and (not allow_zero_train or np.any(invalid & ~zero_coeff)):
        raise ValueError('Zero/near-zero reconstruction outside permitted all-zero train rows')
    scale = np.zeros_like(n)
    np.divide(1, n, out=scale, where=~invalid)
    if sp.issparse(w):
        return w.multiply(scale[:,None]).tocsr(), r*scale[:,None]
    return w*scale[:,None], r*scale[:,None]


def evaluate(scores, y, name, out, classes):
    if not np.isfinite(scores).all():
        raise ValueError('Invalid classification scores')
    i = np.arange(len(y)); pred = scores.argmax(1)
    other = scores.copy(); other[i,y] = -np.inf
    rival = other.argmax(1); margin = scores[i,y]-scores[i,rival]
    np.savez_compressed(out/f'{name}.npz', scores=scores, label=y, pred=pred,
                        rival=rival, margin=margin, true_score=scores[i,y])
    row = dict(method=name, accuracy=100*float((pred==y).mean()), mean_margin=float(margin.mean()),
               median_margin=float(np.median(margin)), n_test=len(y))
    per = [dict(method=name, class_id=c, accuracy=100*float((pred[y==c]==c).mean()),
                mean_margin=float(margin[y==c].mean())) for c in range(classes)]
    print(name, json.dumps(row), flush=True)
    return row, per


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(args):
    from eval_clip_failure import config, features, fingerprint, PROMPT
    from datasets.data_manager import DatasetManager
    cfg = config('cifar100', args); dm = DatasetManager(cfg)
    z = features(dm,cfg,args)
    ty, y = z['train_y'], z['test_y']; C = len(dm.class_names)
    if C != 100 or len(ty)!=50000 or len(y)!=10000 or not np.array_equal(ty,dm.train_targets) or not np.array_equal(y,dm.test_targets):
        raise ValueError('Expected standard full CIFAR100 50k train / 10k test with aligned labels')
    if not np.array_equal(np.unique(ty),np.arange(C)) or not np.array_equal(np.unique(y),np.arange(C)):
        raise ValueError('Class IDs invalid')
    raw = {k:unit(z[k].astype(np.float32)) for k in ('train','test','text')}
    cache = Path(args.attribute_cache); cache.mkdir(parents=True,exist_ok=True)
    D, mu_i, mu_t, words = dictionary(cfg,args,cache)
    centered = {k:unit(v-(mu_t if k=='text' else mu_i)) for k,v in raw.items()}
    key = hashlib.sha256(D.tobytes()+mu_i.tobytes()+mu_t.tobytes()+json.dumps([fingerprint(dm,cfg),args.penalty,args.solver,args.max_iter,args.tol,args.decomp_batch,'v1']).encode()).hexdigest()[:24]
    folder=cache/key; out=Path(args.output)/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    start=time.monotonic()
    rows, per, diag = [], [], {}
    def record(name, s):
        a,b=evaluate(s,y,name,out,C);rows.append(a);per.extend(b);write_csv(out/'summary.csv',rows);write_csv(out/'per_class.csv',per)
    for e,x in [('E0',raw),('E1',centered)]:
        record(e+'-T', x['test']@x['text'].T)
        record(e+'-V', x['test']@unit(mean_bank(x['train'],ty,C)).T)
    coeff, recon = {}, {}
    for split in ('text','test','train'):
        w,g,it=decompose(centered[split],D,args,folder,split)
        w.eliminate_zeros()
        coeff[split], recon[split]=normalize_coeff(w,D,allow_zero_train=(split=='train'))
        nnz=np.diff(w.indptr)
        valid=nnz>0
        if not valid.any():
            raise ValueError(f'No valid reconstructions: {split}')
        # A zero direction has no cosine. Store NaN, report valid-only means.
        cos=np.full(len(w.indptr)-1,np.nan,dtype=np.float32)
        orig_cos=cos.copy()
        cos[valid]=(centered[split][valid]*recon[split][valid]).sum(1)
        original_recon=unit(recon[split][valid]+(mu_t if split=='text' else mu_i))
        orig_cos[valid]=(raw[split][valid]*original_recon).sum(1)
        np.savez_compressed(out/f'diagnostics_{split}.npz',centered_cosine=cos,original_cosine=orig_cos,nnz=nnz,valid_reconstruction=valid,zero_indices=np.flatnonzero(~valid),relative_duality_gap=g)
        diag[split]=dict(n=len(cos),n_valid=int(valid.sum()),n_zero=int((~valid).sum()),zero_pct=float(100*(~valid).mean()),mean_centered_cosine=float(cos[valid].mean()),mean_original_cosine=float(orig_cos[valid].mean()),mean_nnz=float(nnz.mean()),gap_p95=float(np.quantile(g,.95)),gap_max=float(g.max()),fraction_gap_above_tol=float((g>args.tol).mean()),iterations_max=max(it))
        print(split,diag[split],flush=True)
        if split=='train':
            train_valid=valid
    # Matched-support controls are auxiliary, not replacements for the original 8 groups.
    if not train_valid.all():
        missing=np.flatnonzero(~train_valid)
        print('Zero train rows (no attribute evidence):',missing.tolist(),flush=True)
        write_csv(out/'zero_train_samples.csv',[dict(train_index=int(i),class_id=int(ty[i]),class_name=dm.class_names[int(ty[i])]) for i in missing])
    control_rows, control_per = [], []
    for e,x in [('E0',raw),('E1',centered)]:
        bank=unit(mean_bank(x['train'][train_valid],ty[train_valid],C))
        row,pc=evaluate(x['test']@bank.T,y,e+'-V-matched',out,C)
        row['n_train']=int(train_valid.sum())
        full_row=next(r for r in rows if r['method']==e+'-V')
        row['delta_vs_full_pp']=row['accuracy']-full_row['accuracy']
        control_rows.append(row);control_per.extend(pc)
    write_csv(out/'matched_support_summary.csv',control_rows)
    write_csv(out/'matched_support_per_class.csv',control_per)
    np.savez_compressed(out/'train_support_mask.npz',valid=train_valid,zero_indices=np.flatnonzero(~train_valid),labels=ty)
    # All E0/E1/E2 visual banks average UNIT sample representations, then normalize.
    # Normalization of coefficients uses reconstructed feature norm, not coefficient norm.
    Bv,Rv=normalize_coeff(mean_bank(coeff['train'],ty,C),D)
    Bt,Rt=coeff['text'].toarray(),recon['text']
    for suffix,B,R in [('T',Bt,Rt),('V',Bv,Rv)]:
        full=recon['test']@R.T
        match=np.asarray(coeff['test']@B.T)
        inter=full-match
        # Independent computation of the same identity on a small subset.
        a=coeff['test'][:32].toarray();h=(a@D)@D.T-a
        np.testing.assert_allclose((a+h)@B.T,full[:len(a)],rtol=2e-4,atol=2e-5)
        record('E2-'+suffix,full);record('E3-'+suffix,match)
        np.savez_compressed(out/f'contributions_{suffix}.npz',match=match,interaction=inter)
    np.savez_compressed(out/'banks.npz',text_coeff=Bt,visual_coeff=Bv,dict=D,mu_image=mu_i,mu_text=mu_t,train_y=ty,test_y=y)
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(args),class_names=list(dm.class_names),prompt=PROMPT,
        raw_sparse_cache=str(folder.resolve()),diagnostics=diag,elapsed_seconds=time.monotonic()-start,
        n_valid_train=int(train_valid.sum()),zero_train_indices=np.flatnonzero(~train_valid).tolist(),
        note='Ordinary 100-way classification. E2 is centered reconstruction cosine, NOT original-space re-added-mean SpLiCE inference. Raw weights cached. Visual prototypes average unit per-image representations with all-zero train coefficients contributing zero. E0/E1 full baselines unchanged; separate matched-support controls. Reconstruction cosines exclude undefined zero directions and record counts. No FSCIL or test tuning.'),indent=2),encoding='utf-8')
    (out/'vocabulary.txt').write_text('\n'.join(words),encoding='utf-8')
    if any(v['fraction_gap_above_tol']>.05 for v in diag.values()):
        print('WARNING: solver gaps exceed tolerance for >5% of at least one split; treat E2/E3 as provisional, check convergence before conclusions.',flush=True)
    print('DONE:',out,flush=True)


def self_test():
    rng=np.random.default_rng(3);D=unit(rng.normal(size=(32,8)).astype(np.float32));x=unit(rng.normal(size=(12,8)).astype(np.float32))
    dt=torch.from_numpy(D);xt=torch.from_numpy(x);L=float(torch.linalg.eigvalsh(dt.T@dt).max())*1.001
    w,g,_=fista(xt,dt,.1,L,2000,.001);assert float(g.max())<.002
    a,r=normalize_coeff(sp.csr_matrix(w.numpy()),D);b,p=normalize_coeff(mean_bank(a,np.repeat(np.arange(3),4),3),D)
    h=(a.toarray()@D)@D.T-a.toarray();np.testing.assert_allclose((a.toarray()+h)@b.T,r@p.T,atol=2e-6)
    # Verify policy C: all-zero TRAIN row contributes zero; normalizing the
    # class average is equivalent to dropping that row, not changing others.
    W=sp.csr_matrix(np.array([[1.,0.,0.],[0.,0.,0.],[0.,1.,0.]],dtype=np.float32))
    eye=np.eye(3,dtype=np.float32)
    aa,rr=normalize_coeff(W,eye,allow_zero_train=True)
    np.testing.assert_array_equal(rr[1],np.zeros(3,dtype=np.float32))
    labs=np.array([0,0,0])
    _,pall=normalize_coeff(mean_bank(aa,labs,1),eye)
    _,pvalid=normalize_coeff(mean_bank(aa[[0,2]],labs[[0,2]],1),eye)
    np.testing.assert_allclose(pall,pvalid,atol=1e-7)
    for bad,dd,allow in [(W,eye,False),(np.array([[1.,1.]],dtype=np.float32),np.array([[1.,0.],[-1.,0.]],dtype=np.float32),True)]:
        try:
            normalize_coeff(bad,dd,allow_zero_train=allow)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid zero reconstruction was accepted')
    print('Synthetic solver / normalized reconstruction / match+interaction / zero-train policy: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default=None);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone',choices=['ViT-B/16'],default='ViT-B/16');p.add_argument('--batch',type=int,default=64);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--attribute-cache',default='output/attribute_foundation_cache');p.add_argument('--output',default='output/attribute_foundation/cifar100')
    p.add_argument('--vocab-size',type=int,default=10000);p.add_argument('--penalty',type=float,default=.25)
    p.add_argument('--solver',choices=['fista','lasso'],default='fista');p.add_argument('--decomp-batch',type=int,default=128);p.add_argument('--max-iter',type=int,default=300);p.add_argument('--tol',type=float,default=.01)
    p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.penalty<=0 or args.vocab_size<1 or args.decomp_batch<1 or args.max_iter<1 or args.tol<=0 or args.batch<1:p.error('Invalid parameters')
    if args.self_test:self_test()
    else:run(args)
