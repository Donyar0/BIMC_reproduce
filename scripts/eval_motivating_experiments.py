"""Frozen-CLIP motivating experiments for BiMC (no optimization).

Run from repository root. Test labels are used only for reporting.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-12)


def components(t, v, g):
    return g, v - t - g


def classifier(t, g, r, a, b):
    return t + a * g + b * r


def rates(pred, y, base, current):
    masks = {
        "all": torch.ones_like(y, dtype=torch.bool),
        "base": y < base,
        "incremental": y >= base,
        "current": y >= current,
        "past_incremental": (y >= base) & (y < current),
    }
    out = {}
    for key, mask in masks.items():
        out[key + "_n"] = int(mask.sum())
        out[key + "_acc"] = (100 * float((pred[mask] == y[mask]).float().mean())
                             if mask.any() else None)
    b, n = out["base_acc"], out["incremental_acc"]
    out["harmonic_acc"] = (2*b*n/(b+n) if b+n else 0.) if b is not None and n is not None else None
    out["novel_to_base_pct"] = 100 * float((pred[y >= base] < base).float().mean()) if (y >= base).any() else None
    out["base_to_novel_pct"] = 100 * float((pred[y < base] >= base).float().mean()) if (y < base).any() else None
    return out


def gap_stats(t, v, g):
    d = v - t
    m = d.mean(dim=0, keepdim=True)
    total = d.square().sum(-1).mean()
    residual = (d - g).square().sum(-1).mean()
    return {
        "mean_squared_gap": float(total),
        "own_mean_energy_ratio": float(m.square().sum()/total.clamp_min(1e-12)),
        "fixed_base_shared_energy": float(g.square().sum()),
        "fixed_base_residual_energy": float(residual),
        "fixed_base_cross_term": float(2*((d-g)*g).sum(-1).mean()),
        "mean_cos_text_visual": float((unit(t)*unit(v)).sum(-1).mean()),
        "own_mean_vs_base_cos": float((unit(m)*unit(g)).sum()),
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    torch.manual_seed(7)
    t, v, z = unit(torch.randn(6, 12)), unit(torch.randn(6, 12)), unit(torch.randn(20, 12))
    g = (v[:3]-t[:3]).mean(0, keepdim=True)
    _, r = components(t, v, g)
    torch.testing.assert_close(classifier(t, g, r, 1, 1), v)
    torch.testing.assert_close(classifier(t, g, r, .4, .4), .6*t+.4*v)
    # Identical shared additive term cancels from raw dot-product rankings.
    a, b = z @ t.T, z @ classifier(t, g, r, .7, 0).T
    torch.testing.assert_close(b-a, (z@g.T).expand_as(a)*.7, atol=1e-6, rtol=1e-5)
    stats = gap_stats(t[:3], v[:3], g)
    assert abs(stats["fixed_base_cross_term"]) < 1e-5
    assert 0 <= stats["own_mean_energy_ratio"] <= 1.000001
    print("Synthetic decomposition checks passed.")


@torch.no_grad()
def run(args):
    import numpy as np
    from main import setup_cfg
    from utils.util import set_gpu, set_seed
    from datasets.data_manager import DatasetManager
    from models.bimc import BiMC

    cfg = setup_cfg(args.data_cfg, args.train_cfg)
    seed = cfg.SEED if args.seed is None else args.seed
    set_seed(seed)
    set_gpu(cfg.DEVICE.GPU_ID)
    dm = DatasetManager(cfg)
    model = BiMC(cfg, dm.template, cfg.DEVICE.DEVICE_NAME).eval()
    suites = set(args.suite.split(","))
    if not suites <= {"alignment", "residual", "query"} or not suites:
        raise ValueError("suite must be a comma-separated subset of alignment,residual,query")
    grid = sorted(set(float(x) for x in args.grid.split(",")) | {0., 1.})
    if any(not 0 <= x <= 1 for x in grid):
        raise ValueError("grid values must be in [0,1]")
    beta = float(cfg.DATASET.BETA)
    if not 0 <= beta <= 1:
        raise ValueError("DATASET.BETA must be in [0,1]")
    w = 1-beta
    base = len(dm.class_index_in_task[0])
    out = Path(args.output) / cfg.DATASET.NAME / ("seed_%s_%s" % (seed, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    out.mkdir(parents=True, exist_ok=False)
    (out/"config.txt").write_text(str(cfg)+"\n"+str(vars(args)), encoding="utf-8")
    rows, gaps, classes = [], [], []
    ts, vs = [], []
    g = None

    for session, ids in enumerate(dm.class_index_in_task):
        ids = np.asarray(ids)
        start = sum(len(x) for x in ts)
        if not np.array_equal(ids, np.arange(start, start+len(ids))):
            raise RuntimeError("Expected contiguous class IDs in BiMC class order")
        names = np.asarray(dm.class_names)[ids]
        support = dm.get_dataloader(session, source="train", mode="test", accumulate_past=False)
        st = model.build_task_statistics(names, support, class_index=ids,
                                         calibrate_novel_vision_proto=cfg.TRAINER.BiMC.VISION_CALIBRATION)
        if not torch.equal(torch.unique(st["images_targets"]).cpu(), torch.as_tensor(ids)):
            raise RuntimeError("Support class IDs do not match prototype order")
        lam = cfg.TRAINER.BiMC.LAMBDA_T if cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        # Keep exact BiMC text mixture before final normalization.
        t_new = ((1-lam)*st["text_features"].float()+lam*st["description_proto"].float())
        v_new = st["image_proto"].float()
        ts.append(t_new)
        vs.append(v_new)
        del st, support
        t, v = torch.cat(ts), torch.cat(vs)
        if g is None:
            g = (v-t).mean(0, keepdim=True)
        _, r = components(t, v, g)
        # Reuse encoded queries for every configuration in this session.
        zz, yy, flips = [], [], []
        for batch in dm.get_dataloader(session, source="test", mode="test"):
            images, y = model.parse_batch(batch)
            z = unit(model.extract_img_feature(images))
            zz.append(z)
            yy.append(y.long())
            if "query" in suites:
                flips.append(unit(model.extract_img_feature(images.flip(-1))))
        z, y = torch.cat(zz), torch.cat(yy)
        if int(y.min()) < 0 or int(y.max()) >= len(t):
            raise RuntimeError("Test label outside seen class range")
        z_aug = unit(z+torch.cat(flips)) if flips else None
        full = beta*t+w*v
        ref = (z @ unit(full).T).argmax(-1)
        current = int(ids[0])
        groups = {"seen": slice(None), "base": slice(0,base), "current": slice(current,None)}
        if session:
            groups["incremental"] = slice(base,None)
        for group, sl in groups.items():
            gaps.append({"session":session,"group":group,**gap_stats(t[sl],v[sl],g)})
        for c in range(len(t)):
            classes.append({"session":session,"class_id":c,"class_name":str(dm.class_names[c]),
                            "gap_l2":float((v[c]-t[c]).norm()),
                            "residual_l2":float(r[c].norm()),
                            "text_visual_cos":float((unit(t[c])*unit(v[c])).sum())})

        def record(name, p, score, a=None, b=None, metric="cosine"):
            pred = score.argmax(-1)
            if score.shape[1] > 1:
                target_score = score.gather(1,y[:,None]).squeeze(1)
                top = score.topk(2,dim=1)
                competitor = torch.where(top.indices[:,0]==y,top.values[:,1],top.values[:,0])
                margin = target_score-competitor
                margin_all = float(margin.mean())
                margin_base = float(margin[y<base].mean()) if (y<base).any() else None
                margin_inc = float(margin[y>=base].mean()) if (y>=base).any() else None
            else:
                margin_all = margin_base = margin_inc = None
            row = {"session":session,"experiment":name,"metric":metric,"a":a,"b":b,
                   "mean_cos_to_visual":float((unit(p)*unit(v)).sum(-1).mean()) if p is not None else None,
                   "mean_cos_to_visual_base":float((unit(p[:base])*unit(v[:base])).sum(-1).mean()) if p is not None else None,
                   "mean_cos_to_visual_incremental":float((unit(p[base:])*unit(v[base:])).sum(-1).mean()) if p is not None and session else None,
                   "mean_l2_to_visual":float((p-v).norm(dim=-1).mean()) if p is not None else None,
                   "rms_move_from_text":float((p-t).square().sum(-1).mean().sqrt()) if p is not None else None,
                   "margin_all":margin_all,"margin_base":margin_base,"margin_incremental":margin_inc,
                   "corrected_vs_bimc":int(((pred==y)&(ref!=y)).sum()),
                   "broken_vs_bimc":int(((pred!=y)&(ref==y)).sum()),
                   **rates(pred,y,base,current)}
            rows.append(row)

        def eval_p(name, p, a=None, b=None):
            record(name,p,z @ unit(p).T,a,b)
            if args.dot_control:
                record(name,p,z @ p.T,a,b,"dot")

        eval_p("text",t,0.,0.)
        eval_p("visual",v,1.,1.)
        eval_p("bimc_core",full,w,w)
        if "alignment" in suites:
            for k in sorted(set(grid)|{w}):
                for name,a,b in [("shared_only",k,0.),("class_only",0.,k),("full_alignment",k,k)]:
                    eval_p(name,classifier(t,g,r,a,b),a,b)
                if args.factorial:
                    for j in grid:
                        eval_p("factorial",classifier(t,g,r,k,j),k,j)
            # Match RMS displacement in the original embedding coordinates.
            # Use only support-derived g,r; never optimize coefficients on query labels.
            ng, nr = float(g.norm()), float(r.square().sum(-1).mean().sqrt())
            if min(ng,nr) > 1e-12:
                for k in grid:
                    a = k*min(ng,nr)/ng
                    b = k*min(ng,nr)/nr
                    eval_p("equal_move_shared",classifier(t,g,r,a,0.),a,0.)
                    eval_p("equal_move_class",classifier(t,g,r,0.,b),0.,b)
            # Exact consistency: full alignment at original coefficient equals BiMC core.
            torch.testing.assert_close(classifier(t,g,r,w,w),full,atol=1e-6,rtol=1e-5)
        if "residual" in suites:
            # Text-prototype span of seen classes; SVD rank recorded, not selected on test.
            _, s, vh = torch.linalg.svd(t, full_matrices=False)
            rank = int((s > s.max()*1e-6).sum())
            q = vh[:rank].T
            project = lambda x: (x@q)@q.T
            zp, vp = project(z), project(v)
            zo, vo = z-zp, v-vp
            record("visual_in_text_span",None,unit(zp)@unit(vp).T,metric="cosine")
            ortho_score = unit(zo)@unit(vo).T
            record("visual_outside_text_span",None,ortho_score,metric="cosine")
            for k in grid:
                record("bimc_plus_visual_residual",None,(1-k)*(z@unit(full).T)+k*ortho_score,b=k,metric="score_mix")
            gaps.append({"session":session,"group":"text_span","rank":rank,
                         "feature_dim":t.shape[1],"visual_residual_energy":float(vo.square().sum(-1).mean()),
                         "query_residual_energy":float(zo.square().sum(-1).mean())})
        if "query" in suites:
            record("bimc_query_flip_mean",full,z_aug@unit(full).T,metric="cosine")

        write_csv(out/"accuracy.csv",rows)
        write_csv(out/"gap_stats.csv",gaps)
        write_csv(out/"per_class_gap.csv",classes)
        with (out/"results.json").open("w", encoding="utf-8") as f:
            json.dump({"accuracy":rows,"gaps":gaps,"classes":classes},f,indent=2,ensure_ascii=False,allow_nan=False)
        print("Session",session,"BiMC core",rates(ref,y,base,current),"->",out,flush=True)
    print("Results:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_cfg")
    p.add_argument("--train_cfg")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--suite",default="alignment",help="alignment,residual,query (comma-separated)")
    p.add_argument("--grid",default="0,0.25,0.5,0.75,1")
    p.add_argument("--factorial",action="store_true",help="full two-factor a,b grid")
    p.add_argument("--dot_control",action="store_true",help="include unnormalized dot-product control")
    p.add_argument("--output",default="output/motivating_experiments")
    p.add_argument("--self_test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_cfg or not args.train_cfg:
        p.error("--data_cfg and --train_cfg are required")
    run(args)


if __name__=="__main__":
    main()
