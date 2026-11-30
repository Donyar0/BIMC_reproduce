"""VRPL: semantic virtual competitors participate directly in recurrent classifier updates.
Virtual class idea inspired by DPCL (Mao et al., CVPR Findings 2026).
Only seen-class support statistics are required at inference.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from single_flow.loop_classifier import LoopClassifier,make_episode,initial_weights,loss_for,unit

# R1/R2 reproduce ordinary Loop controls. R3/R4 differ only in virtual state
# reconstruction; R5 adds intermediate virtual classification and semantic KD.
SPECS={'R1':(False,'none',False),'R2':(True,'none',False),
       'R3':(True,'static',False),'R4':(True,'dynamic',False),
       'R5':(True,'dynamic',True)}


def semantic_mixtures(text,number=10,mix=3):
    """Deterministic local semantic neighborhoods of seen classes only.
    Select distinct sets using text cosine similarity. Equal mixture weights.
    No learned class-specific parameters or unseen labels.
    """
    n=len(text)
    k=min(mix,n)
    if k<2 or number<1:
        raise ValueError('Need at least two classes and one virtual class')
    sim=(unit(text.detach())@unit(text.detach()).T)
    sim.fill_diagonal_(-float('inf'))
    neighbors=sim.argsort(dim=-1,descending=True).cpu().tolist()
    sets={}
    for i in range(n):
        key=tuple(sorted([i]+neighbors[i][:k-1]))
        if key not in sets:
            idx=torch.tensor(key,device=text.device)
            sub=sim[idx[:,None],idx[None,:]]
            off=~torch.eye(k,dtype=torch.bool,device=text.device)
            sets[key]=float(sub[off].mean())
    # Prefer potentially confusable groups, not arbitrary distant combinations.
    keys=sorted(sets,key=lambda x:(-sets[x],x))[:number]
    return torch.tensor(keys,device=text.device,dtype=torch.long)


class VirtualLoop(LoopClassifier):
    def __init__(self,dim,hidden=256,heads=4,depth=4,max_update=.2,
                 max_drift=.35,virtual_mode='dynamic',virtual_count=10,mix=3):
        super().__init__(dim,hidden,heads,'shared',depth,max_update,max_drift)
        if virtual_mode not in ('none','static','dynamic'):
            raise ValueError(virtual_mode)
        self.virtual_mode=virtual_mode
        self.virtual_count=virtual_count
        self.mix=mix
        # Same real-token backbone as stable Loop. Separate real-to-virtual
        # attention makes explicit where the additional interaction enters.
        if virtual_mode!='none':
            self.rv_norm=nn.LayerNorm(hidden)
            self.rv=nn.MultiheadAttention(hidden,heads,batch_first=True)
            self.virtual_type=nn.Parameter(torch.zeros(hidden))
            self.rv_gate=nn.Parameter(torch.tensor(-2.))
        self.last_virtual=[]

    def forward(self,visual,text,counts,is_base,is_current,dispersion,*,steps=None,
                initial=None,freeze_history=False,return_virtual=False):
        if self.virtual_mode=='none':
            path=super().forward(visual,text,counts,is_base,is_current,dispersion,
                                 steps=steps,initial=initial,freeze_history=freeze_history)
            return (path,[],None) if return_virtual else path
        w=initial_weights(visual,text,counts) if initial is None else initial
        origin=w
        steps=self.depth if steps is None else steps
        if steps<1:
            raise ValueError('steps must be positive')
        combos=semantic_mixtures(text,self.virtual_count,self.mix)
        vv=unit(visual[combos].mean(1))
        vt=unit(text[combos].mean(1))
        # Virtual slots carry the same modalities and metadata as real slots.
        # They are not assigned to arbitrary orthogonal targets.
        vm=torch.zeros((len(combos),4),device=w.device,dtype=w.dtype)
        vm[:,0]=torch.log1p(counts[combos].float().mean(1))/math.log(501)
        vm[:,3]=dispersion[combos].mean(1)
        meta=torch.stack((torch.log1p(counts.float())/math.log(501),
                          is_base.float(),is_current.float(),dispersion.float()),-1)
        path=[]; virtual_path=[]
        for _ in range(steps):
            source=origin if self.virtual_mode=='static' else w
            vw=unit(source[combos].mean(1))
            h=self.input(torch.cat((w,visual,text,meta),-1)).unsqueeze(0)
            h=self.blocks[0](h)
            hv=self.input(torch.cat((vw,vv,vt,vm),-1)).unsqueeze(0)+self.virtual_type
            h=h+self.rv_gate.sigmoid()*self.rv(self.rv_norm(h),
                       self.rv_norm(hv),self.rv_norm(hv),need_weights=False)[0]
            delta=self.output(h.squeeze(0))
            delta=delta-(delta*w).sum(-1,keepdim=True)*w
            delta=delta*(self.max_update/delta.norm(dim=-1,keepdim=True).clamp_min(self.max_update))
            if freeze_history:
                delta=delta*is_current[:,None]
            w=unit(w+delta)
            if self.max_drift is not None:
                cos=(w*origin).sum(-1,keepdim=True).clamp(-1,1)
                bound=1-self.max_drift**2/2
                tangent=unit(w-cos*origin)
                capped=bound*origin+math.sqrt(1-bound**2)*tangent
                w=torch.where(cos<bound,capped,w)
            path.append(w)
            # Virtual classifier for auxiliary training after the current update.
            # For static control its anchor remains unchanged across rounds.
            virtual_path.append(unit((origin if self.virtual_mode=='static' else w)[combos].mean(1)))
        return (path,virtual_path,combos) if return_virtual else path


def train_vrpl(groups,text,*,variant,epochs,iterations,hidden=256,heads=4,
               shot=5,queries=8,old_support=128,lr=2e-4,seed=1,device='cuda',
               depth=4,max_update=.2,max_drift=.35,virtual_count=10,mix=3,
               virtual_weight=.1,semantic_weight=.1,temperature=.05,
               retention=.2,anchor=.5,min_classes=20):
    stable,mode,aux=SPECS[variant]
    torch.manual_seed(seed)
    model=VirtualLoop(text.shape[-1],hidden,heads,depth,max_update,
                      max_drift if stable else None,mode,virtual_count,mix).to(device)
    rng=torch.Generator().manual_seed(seed+123)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    hist=[]
    for epoch in range(epochs):
        model.train()
        totals=[0.]*6
        for _ in range(iterations):
            v,t,n,b,c,d,q,y=make_episode(groups,text,rng,shot,old_support,queries,min_classes,device)
            init=initial_weights(v,t,n)
            path,vpath,combos=model(v,t,n,b,c,d,initial=init,return_virtual=True)
            if aux:
                # Query sets are balanced and disjoint from support sets.
                # Same class combinations create visual query mixtures and
                # semantic text anchors; no test data or unseen text is used.
                qclass=q.reshape(len(v),queries,-1)
                pq=unit(qclass[combos].mean(1)).flatten(0,1)
                pt=unit(t[combos].mean(1))
                py=(len(v)+torch.arange(len(combos),device=device)).repeat_interleave(queries)
                teacher=(q@t.T/temperature).softmax(-1).detach()
            ls=[]; cs=[]; vs=[]; ks=[]
            for i,w in enumerate(path):
                l,ce,_=loss_for(w,init,q,y,c,temperature,retention,anchor)
                vc=ce.new_zeros(()); kd=ce.new_zeros(())
                if aux:
                    virtual_w=unit(.5*vpath[i]+.5*pt)
                    bank=torch.cat((w,virtual_w),0)
                    # Real and synthetic queries compete against the same bank.
                    # Real CE from loss_for is retained for a matched baseline.
                    vc=.5*(F.cross_entropy(pq@bank.T/temperature,py)+
                            F.cross_entropy(q@bank.T/temperature,y))
                    kd=F.kl_div(F.log_softmax(q@w.T/temperature,dim=-1),teacher,
                                reduction='batchmean')
                    l=l+virtual_weight*vc+semantic_weight*kd
                ls.append(l); cs.append(ce); vs.append(vc); ks.append(kd)
            loss=torch.stack(ls).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss '+variant)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            with torch.no_grad():
                acc=(q@path[-1].T).argmax(-1).eq(y).float().mean()*100
                drift=(path[-1]-init).norm(dim=-1).mean()
            for j,x in enumerate((loss,torch.stack(cs).mean(),torch.stack(vs).mean(),
                                  torch.stack(ks).mean(),acc,drift)):
                totals[j]+=float(x.detach())
        row=dict(epoch=epoch+1,**{k:v/iterations for k,v in zip(
            ('loss','real_ce','virtual_ce','semantic_kd','episode_acc','drift'),totals)})
        hist.append(row)
        print(f'{variant} epoch={epoch+1} loss={row["loss"]:.5f} acc={row["episode_acc"]:.2f}',flush=True)
    return model.eval().requires_grad_(False),hist
