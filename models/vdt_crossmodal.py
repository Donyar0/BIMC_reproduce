"""Visual-guided recurrent text calibration. Only text prototypes are changed."""
import json
import torch
from torch import nn
from torch.nn import functional as F
from models.vdt_loop import LoopTextAdapter, pack_description_bank
from models.vdt_objective import linear_adapter_ce, support_feature_moments
from models.vdt_mixture import LoopMixer


class CrossModalLoop(LoopTextAdapter):
    def __init__(self, embed_dim=512, hidden=128, heads=4, loops=4,
                 ratio=.2, dropout=.1, mode="cross", strength=.25,
                 kappa=10., memory_rate=.5, mix_schedule="scheduled"):
        super().__init__(embed_dim,hidden,heads,loops,ratio,dropout)
        if mode not in ("episodic_text","cross","scheduled","gated","memory","mix_uniform","mix_global","mix_router"):
            raise ValueError("Invalid cross-modal mode")
        if strength<0 or kappa<0 or not 0<memory_rate<=1:
            raise ValueError("Invalid visual injection settings")
        self.mode=mode
        if mix_schedule not in ("uniform","scheduled"):
            raise ValueError("Invalid mixture schedule")
        self.mix_schedule=mix_schedule
        self.mixer=LoopMixer(loops,mode[4:]) if mode.startswith("mix_") else None
        self.strength=float(strength)
        self.kappa=float(kappa)
        self.memory_rate=float(memory_rate)
        # Preserve the initial self-attention weights and outer RNG sequence.
        if mode!="episodic_text":
            with torch.random.fork_rng(devices=[]):
                self.visual_norm=nn.LayerNorm(embed_dim)
                self.visual_down=nn.Linear(embed_dim,hidden)
                self.cross_norm=nn.LayerNorm(hidden)
                self.cross=nn.MultiheadAttention(hidden,heads,dropout=0.,batch_first=True)
                self.cross_up=nn.Linear(hidden,embed_dim,bias=False)

    def forward(self, descriptions, valid_mask, support=None, return_info=False):
        if self.mode=="episodic_text":
            out=super().forward(descriptions,valid_mask)
            return (out,{"gate_mean":0.,"loop_weights":[0.]*self.loops}) if return_info else out
        if descriptions.ndim!=3 or valid_mask.shape!=descriptions.shape[:2]:
            raise ValueError("Expected text [C,M,D] and mask [C,M]")
        if not bool(valid_mask.any(1).all()):
            raise ValueError("Empty description set")
        if support is None or support.ndim!=3 or support.shape[0]!=descriptions.shape[0] or support.shape[-1]!=descriptions.shape[-1] or support.shape[1]<2:
            raise ValueError("Expected visual support [C,K,D], K>=2")
        x=F.normalize(descriptions.to(self.down.weight.dtype),dim=-1)
        v=F.normalize(support.detach().to(x),dim=-1)
        k=v.shape[1]
        # Leave-one-out agreement avoids including a sample in its own reference.
        loo=F.normalize(v.sum(1,keepdim=True)-v,dim=-1)
        agreement=(v*loo).sum(-1).mean(1).clamp(0.,1.)
        gate=k/(k+self.kappa)*agreement if self.mode in ("gated","memory") else torch.ones_like(agreement)
        keys=self.visual_down(self.visual_norm(v))
        h=x
        memory=None
        weights=[]
        candidates=[]
        for l in range(self.loops):
            u=self.block(self.down(self.in_norm(h)),src_key_padding_mask=~valid_mask)
            r=self.cross(self.cross_norm(u),keys,keys,need_weights=False)[0]
            if self.mode=="memory":
                memory=r if memory is None else (1-self.memory_rate)*memory+self.memory_rate*r
                r=memory
            # Same mean coefficient for uniform and increasing schedules.
            scheduled=self.mode in ("scheduled","gated","memory") or (self.mixer is not None and self.mix_schedule=="scheduled")
            w=self.strength*2*(l+1)/(self.loops+1) if scheduled else self.strength
            weights.append(w)
            update=(self.up(u)+w*gate[:,None,None]*self.cross_up(r))/self.scale
            h=F.normalize(self.out_norm((1-self.ratio)*x+self.ratio*update),dim=-1)
            h=h.masked_fill(~valid_mask.unsqueeze(-1),0.)
            if self.mixer is not None:
                candidates.append(F.normalize(h.sum(1)/valid_mask.sum(1,keepdim=True),dim=-1))
        mix_weights=None
        if self.mixer is None:
            out=F.normalize(h.sum(1)/valid_mask.sum(1,keepdim=True),dim=-1)
        else:
            out,mix_weights=self.mixer(torch.stack(candidates,dim=1),x,v,valid_mask)
        if return_info:
            info={"gate_mean":float(gate.mean().detach()),"loop_weights":weights,
                  "agreement_mean":float(agreement.mean().detach()),"support_count":k}
            if mix_weights is not None:
                info["mixture_weights"]=mix_weights.detach().cpu().tolist()
                cand=torch.stack(candidates,dim=1)
                info["first_last_cosine"]=float(F.cosine_similarity(cand[:,0],cand[:,-1],dim=-1).mean())
            return out,info
        return out


def class_pools(labels, classes):
    pools=[(labels==c).nonzero(as_tuple=True)[0] for c in classes]
    if not pools or any(len(p)==0 for p in pools):
        raise ValueError("Missing class support")
    return pools


def draw_episode(pools, shots, queries, generator):
    """All seen base classes, independent support/query indices."""
    if min(shots,queries)<1 or any(len(p)<shots+queries for p in pools):
        raise ValueError("Not enough base samples for disjoint support/query")
    draws=torch.stack([p[torch.randperm(len(p),generator=generator)[:shots+queries].to(p.device)] for p in pools])
    return draws[:,:shots],draws[:,shots:]


def fit_crossmodal(adapter,state,cfg,beta,seed):
    c=cfg
    x=F.normalize(state["images_features"].detach().float(),dim=-1)
    y=state["images_targets"].long()
    packed,mask,classes=pack_description_bank(state["vdt_features"],state["vdt_targets"])
    if not torch.equal(classes,torch.arange(len(classes),device=classes.device)):
        raise ValueError("Expected contiguous base class labels")
    pools=class_pools(y,classes)
    # Keep the same episodes, query count and optimizer updates as C0-C3.
    # Only change the visual classifier used by Fusion CE.
    fusion_mode=c.M1_FUSION_VISUAL
    if fusion_mode not in ("support", "full_loo"):
        raise ValueError("M1_FUSION_VISUAL must be support or full_loo")
    if fusion_mode=="full_loo":
        full_sums,full_counts=support_feature_moments(x,y,len(classes))
        if not bool((full_counts>=2).all()):
            raise ValueError("Full LOO requires at least two base samples per class")
        full_visual=F.normalize(state["image_proto"].detach().float(),dim=-1)
        if full_visual.shape!=full_sums.shape:
            raise ValueError("Full visual prototypes do not align with base classes")
    print("M1_FUSION_VISUAL_JSON:"+json.dumps({
        "mode":fusion_mode,"base_classes":len(classes),
        "base_samples":len(x),"episodes":c.M1_EPISODES,
        "queries_per_class":c.M1_QUERY},sort_keys=True))
    gen=torch.Generator(device="cpu").manual_seed(int(seed)+701)
    if min(c.M1_EPISODES,c.VDT_EPOCHS,c.M1_SUPPORT,c.M1_BASE_SUPPORT,c.M1_QUERY)<1:
        raise ValueError("Invalid episode configuration")
    if min(c.M1_SUPPORT,c.M1_BASE_SUPPORT)<2:
        raise ValueError("Need at least two visual supports")
    adapter.train()
    opt=torch.optim.AdamW(adapter.parameters(),lr=c.VDT_LR,weight_decay=c.VDT_WEIGHT_DECAY)
    with torch.enable_grad():
        for epoch in range(c.VDT_EPOCHS):
            loss_sum=0.
            for step in range(c.M1_EPISODES):
                # Alternate few-shot and richer support to train both regimes.
                shots=c.M1_SUPPORT if step%2==0 else c.M1_BASE_SUPPORT
                si,qi=draw_episode(pools,shots,c.M1_QUERY,gen)
                support=x[si]
                query=x[qi].flatten(0,1)
                labels=y[qi].reshape(-1)
                text=adapter(packed,mask,support)
                if fusion_mode=="full_loo":
                    # The independent query is excluded from its own visual
                    # centroid; negative classes use full base prototypes.
                    # Cross-attention still sees only the disjoint support.
                    loss=linear_adapter_ce(
                        query,labels,text,visual_prototypes=full_visual,
                        beta=beta,mode="fusion_ce",support_sums=full_sums,
                        support_counts=full_counts)
                else:
                    visual=F.normalize(support.mean(1),dim=-1)
                    weights=F.normalize(beta*text+(1-beta)*visual,dim=-1)
                    loss=F.cross_entropy(100*(query@weights.T),labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum+=loss.detach().item()
            print("M1_EPISODE epoch={}/{} fusion_ce={:.6f}".format(epoch+1,c.VDT_EPOCHS,loss_sum/c.M1_EPISODES))
    adapter.eval().requires_grad_(False)


@torch.no_grad()
def current_text_prototypes(adapter,state,cfg,seed,session):
    """Compute only arriving classes and cache their text centers, not support images."""
    x=F.normalize(state["images_features"].detach().float(),dim=-1)
    packed,mask,classes=pack_description_bank(state["vdt_features"],state["vdt_targets"])
    expected=torch.as_tensor(state["class_index"],device=classes.device,dtype=torch.long)
    if not torch.equal(classes,expected):
        raise ValueError("Description class IDs do not align with current visual statistics")
    if adapter.mode=="episodic_text":
        return adapter(packed,mask),classes
    pools=class_pools(state["images_targets"],classes)
    count=cfg.M1_BASE_SUPPORT if session==0 else min(len(p) for p in pools)
    if count<2 or any(len(p)<count for p in pools):
        raise ValueError("Insufficient inference support")
    draws=cfg.M1_BASE_DRAWS if session==0 else 1
    if draws<1:
        raise ValueError("M1_BASE_DRAWS must be positive")
    gen=torch.Generator(device="cpu").manual_seed(int(seed)+1701+session)
    out=[]; infos=[]
    for _ in range(draws):
        idx=torch.stack([p[torch.randperm(len(p),generator=gen)[:count].to(p.device)] for p in pools])
        t,info=adapter(packed,mask,x[idx],return_info=True)
        out.append(t)
        infos.append(info)
    info={"session":session,"mode":adapter.mode,"draws":draws,
          "support_count":count,"gate_mean":sum(i["gate_mean"] for i in infos)/draws,
          "agreement_mean":sum(i["agreement_mean"] for i in infos)/draws,
          "loop_weights":infos[0]["loop_weights"]}
    if "mixture_weights" in infos[0]:
        w=torch.tensor([i["mixture_weights"] for i in infos]).mean(0)
        info.update(class_ids=classes.cpu().tolist(),mixture_weights=w.tolist(),
                    mixture_mean=w.mean(0).tolist(),mixture_std=w.std(0,unbiased=False).tolist(),
                    mixture_entropy=float(-(w*w.clamp_min(1e-8).log()).sum(1).mean()),
                    first_last_cosine=sum(i["first_last_cosine"] for i in infos)/draws)
    print("M1_CROSS_JSON:"+json.dumps(info,sort_keys=True))
    return F.normalize(torch.stack(out).mean(0),dim=-1),classes
