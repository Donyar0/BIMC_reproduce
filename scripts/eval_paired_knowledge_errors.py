"""Paired error diagnostics using the original BiMC runner and identical supports.
Run from repository root. No model changes or test-time fitting.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import setup_cfg
from utils.util import set_seed, set_gpu
from engine.engine import Runner
from scripts.eval_clip_failure import write_csv

class DiagnosticRunner(Runner):
    def __init__(self, cfg, out):
        super().__init__(cfg)
        self.out = out
        self.out.mkdir(parents=True, exist_ok=False)
        self.rows = []
        self.class_rows = []
        np.save(self.out / "class_names.npy", np.asarray(self.data_manager.class_names, dtype=str))
        (self.out / "config.yaml").write_text(cfg.dump())

    @torch.no_grad()
    def inference_task_covariance(self, task_id, state_dict):
        model = self.model.module if self.is_distributed else self.model
        dm = self.data_manager
        end = max(dm.class_index_in_task[task_id]) + 1
        base = len(dm.class_index_in_task[0])
        t = F.normalize(state_dict["text_features"].float(), dim=-1)
        d = state_dict["description_proto"].float()
        vcal = state_dict["image_proto"].float()
        x = state_dict["images_features"].float()
        labels = state_dict["images_targets"]
        v = F.normalize(torch.stack([x[labels == c].mean(0) for c in range(end)]), dim=-1)
        beta = self.cfg.DATASET.BETA
        lam = self.cfg.TRAINER.BiMC.LAMBDA_T if self.cfg.TRAINER.BiMC.TEXT_CALIBRATION else 0.
        fused = F.normalize(beta*((1-lam)*t+lam*d)+(1-beta)*vcal, dim=-1)
        loader = dm.get_dataloader(task_id, source="test", mode="test")
        chunks = {k: [] for k in ("label","local_index","feature","text","visual","fusion","bimc","bimc_cosine","description","visual_calibrated")}
        for batch in tqdm(loader, desc=f"diagnostic session {task_id}"):
            images, y = self.parse_batch(batch)
            z = F.normalize(model.extract_img_feature(images).float(), dim=-1)
            actual = model.forward_ours(images,end,base,state_dict["image_proto"],
                state_dict["cov_image"],state_dict["description_proto"],
                state_dict["description_features"],state_dict["description_targets"],
                state_dict["text_features"],beta=beta)
            ts, vs = z@t.T, z@v.T
            values = dict(label=y,local_index=batch["idx"],feature=z,text=ts,visual=vs,
                fusion=.5*(ts+vs),bimc=actual,bimc_cosine=z@fused.T,
                description=z@d.T,visual_calibrated=z@vcal.T)
            for k,a in values.items():
                chunks[k].append(a.detach().cpu().numpy())
        a = {k:np.concatenate(val) for k,val in chunks.items()}
        y = a["label"]
        assert np.array_equal(a["local_index"],np.arange(len(y)))
        assert np.array_equal(y,loader.dataset.labels)
        if loader.dataset.use_path:
            a["sample_path"] = np.asarray(loader.dataset.images,dtype=str)
        # Stable original test index: DatasetManager groups samples by class.
        ids = np.concatenate([np.flatnonzero(dm.test_targets==c) for c in range(end)])
        assert np.array_equal(dm.test_targets[ids],y)
        a["test_index"] = ids
        methods = ("text","fusion","bimc")
        ok = np.stack([a[m].argmax(1)==y for m in methods],axis=1)
        a["correctness_pattern"] = ok.astype(int) @ np.array([4,2,1])
        for m in methods:
            a[m+"_pred"] = a[m].argmax(1)
        for code in range(8):
            mask = a["correctness_pattern"]==code
            self.rows.append(dict(session=task_id,pattern=format(code,"03b"),n=int(mask.sum()),
                base_n=int((mask & (y<base)).sum()),novel_n=int((mask & (y>=base)).sum())))
        for c in range(end):
            mask = y==c
            within = x[labels==c]
            row = dict(session=task_id,class_id=c,class_name=dm.class_names[c],n=int(mask.sum()),
                support_n=len(within),support_cohesion=float((within@v[c]).mean()),
                text_visual_match=float(t[c]@v[c]))
            for name,mat in [("text_neighbor",t@t[c]),("visual_neighbor",v@v[c]),
                             ("visual_to_other_text",t@v[c]),("text_to_other_visual",v@t[c])]:
                mat=mat.clone();mat[c]=-torch.inf
                row[name+"_id"]=int(mat.argmax())
                row[name+"_score"]=float(mat.max())
            for m in methods:
                row[m+"_acc"]=float((a[m+"_pred"][mask]==c).mean())
            self.class_rows.append(row)
        a.update(text_bank=t.cpu().numpy(),visual_bank=v.cpu().numpy(),
                 calibrated_visual_bank=vcal.cpu().numpy(),description_bank=d.cpu().numpy(),
                 fused_bank=fused.cpu().numpy(),support_features=x.cpu().numpy(),
                 support_labels=labels.cpu().numpy())
        np.savez_compressed(self.out/f"session_{task_id:02d}.npz",**a)
        write_csv(self.out/"patterns.csv",self.rows)
        write_csv(self.out/"classes.csv",self.class_rows)
        print("Diagnostic accuracy:", {m:float(ok[:,i].mean()*100) for i,m in enumerate(methods)},flush=True)
        return self.evaluator.calc_accuracy(torch.from_numpy(a["bimc"]).to(self.device),
                                            torch.from_numpy(y).to(self.device),task_id)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data_cfg",required=True)
    p.add_argument("--train_cfg",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    cfg=setup_cfg(args.data_cfg,args.train_cfg)
    if cfg.TRAINER.BiMC.USING_ENSEMBLE:
        p.error("Use the original non-ensemble BiMC config")
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    DiagnosticRunner(cfg,Path(args.output)).run()

if __name__=="__main__":
    main()
