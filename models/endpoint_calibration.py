"""Independent CLIP adaptations of ConCM MPC and FedSPA prototype optimization.
Bidirectional boundary losses adapted from Yin et al., ACM MM 2026, Eq.15-18.
Only statistics of old classes are retained; no old images or sample embeddings.
"""
import math
import json
import torch
from torch import nn
from torch.nn import functional as F

def norm(x):
    return F.normalize(x.float(),dim=-1)

class VisualCompletion(nn.Module):
    """ConCM-inspired class-memory completion, replacing attribute pools with CLIP semantics."""
    def __init__(self, dim, hidden=128, mix=.3):
        super().__init__()
        self.mix=float(mix)
        self.scale=math.sqrt(dim)
        self.qv=nn.Linear(dim,hidden,bias=False)
        self.kv=nn.Linear(dim,hidden,bias=False)
        self.qt=nn.Linear(dim,hidden,bias=False)
        self.kt=nn.Linear(dim,hidden,bias=False)
        self.enc=nn.Sequential(nn.Linear(dim,hidden),nn.GELU())
        self.dec=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,dim))
        self.register_buffer("mem_v",torch.empty(0,dim))
        self.register_buffer("mem_t",torch.empty(0,dim))

    def predict(self, v, t, exclude=None):
        v,t=norm(v),norm(t)
        sv=norm(self.qv(v*self.scale))@norm(self.kv(self.mem_v*self.scale)).T
        st=norm(self.qt(t*self.scale))@norm(self.kt(self.mem_t*self.scale)).T
        a=4*(sv+st)
        if exclude is not None:
            a=a.scatter(1,exclude[:,None],float("-inf"))
        w=torch.softmax(torch.cat((a.new_full((len(v),1),2.),a),dim=1),dim=1)
        h=w[:,:1]*self.enc(v*self.scale)+w[:,1:]@self.enc(self.mem_v*self.scale)
        return norm(self.dec(h))

    def forward(self,v,t):
        return norm((1-self.mix)*norm(v)+self.mix*self.predict(v,t))

    def fit(self,x,y,v,t,epochs,episodes,shots,seed):
        x,y=norm(x.detach()),y.long()
        self.mem_v,self.mem_t=norm(v.detach()),norm(t.detach())
        ids=torch.arange(len(v),device=x.device)
        if len(v)<2 or not torch.equal(y.unique(sorted=True),ids):
            raise ValueError("Base class order mismatch")
        pools=[(y==i).nonzero(as_tuple=True)[0] for i in ids.tolist()]
        if any(len(p)<shots for p in pools):
            raise ValueError("Not enough base support examples")
        gen=torch.Generator(device="cpu").manual_seed(seed+3021)
        self.train()
        opt=torch.optim.AdamW(self.parameters(),lr=.001)
        with torch.enable_grad():
            for ep in range(epochs):
                total=0.
                for _ in range(episodes):
                    sample=torch.stack([p[torch.randperm(len(p),generator=gen)[:shots].to(p.device)] for p in pools])
                    pred=self.predict(x[sample].mean(1),self.mem_t,exclude=ids)
                    loss=F.mse_loss(pred*self.scale,self.mem_v*self.scale)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    total+=loss.item()
                print("ENDPOINT_COMPLETION epoch={} MSE={:.6f}".format(ep+1,total/episodes))
        self.eval().requires_grad_(False)


@torch.no_grad()
def class_stats(x,y,ids,base_var=None,shrink=10.):
    x=norm(x)
    means=[]; variances=[]
    for c in ids.tolist():
        z=x[y==c]
        if len(z)<2:
            raise ValueError("Statistics require >=2 shots")
        means.append(z.mean(0))
        v=z.var(0,unbiased=True)
        if base_var is not None:
            w=(len(z)-1)/(len(z)-1+shrink)
            v=w*v+(1-w)*base_var
        variances.append(v.clamp_min(1e-8))
    return torch.stack(means),torch.stack(variances)


@torch.no_grad()
def old_probes(means,variances,n,seed):
    """Diagonal Gaussian feature replay, NOT the paper's diffusion image synthesis.
    Retain the n candidates most aligned with their own visual centroid from 2n.
    """
    gen=torch.Generator(device=means.device).manual_seed(seed)
    z=means[:,None,:]+variances.sqrt()[:,None,:]*torch.randn(
        len(means),2*n,means.shape[-1],device=means.device,generator=gen)
    z=norm(z)
    quality=(z*norm(means)[:,None,:]).sum(-1)
    idx=quality.topk(n,dim=1).indices
    z=z.gather(1,idx[:,:,None].expand(-1,-1,z.shape[-1]))
    return z.reshape(-1,z.shape[-1]),torch.arange(len(means),device=means.device).repeat_interleave(n)


def boundary_terms(scores,y,old_scores,old_y,start,margin):
    """Unscaled cosine hinge, and current-only CE as in Eq.15-18."""
    own=scores.gather(1,y[:,None]).squeeze(1)
    ce=F.cross_entropy(100*scores[:,start:],y-start)
    fwd=F.relu(scores[:,:start].max(1).values-own+margin).mean()
    old_own=old_scores.gather(1,old_y[:,None]).squeeze(1)
    rev=F.relu(old_scores[:,start:].max(1).values-old_own+margin).mean()
    return ce,fwd,rev


class EndpointCalibrator:
    """Train only the arriving class residual; historical endpoints remain fixed."""
    def __init__(self,cfg,beta,seed):
        self.cfg=cfg
        self.beta=float(beta)
        self.seed=int(seed)
        self.completion=None
        self.means=None
        self.vars=None
        self.text_bank=None
        self.visual_bank=None
        self.base_var=None

    @torch.no_grad()
    def update(self,state,merged,core,session):
        c=self.cfg
        mode=c.ENDPOINT_MODE
        if mode not in ("visual","text") or c.ENDPOINT_PROBES<1 or not 0<=c.ENDPOINT_MIX<=1:
            raise ValueError("Invalid endpoint settings")
        x=norm(state["images_features"])
        y=state["images_targets"].long()
        ids=torch.as_tensor(state["class_index"],device=y.device,dtype=torch.long)
        start=int(ids[0]); n=len(ids)
        if not torch.equal(ids,torch.arange(start,start+n,device=y.device)) or not torch.equal(y.unique(sorted=True),ids):
            raise ValueError("Expected contiguous current class labels")
        if session and (len(self.means)!=start or len(self.text_bank)!=start):
            raise ValueError("Historical bank order mismatch")
        # Preserve exact original BiMC text interpolation for visual-only experiments.
        t0=(1-c.VDT_ORIGINAL_LAMBDA_T)*state["text_features"].float()+c.VDT_ORIGINAL_LAMBDA_T*state["description_proto"].float()
        raw=state["raw_visual_proto"].float()
        mu,var=class_stats(x,y,ids,self.base_var)
        if session==0:
            self.base_var=var.mean(0)
        sums=x.new_zeros(n,x.shape[-1])
        sums.index_add_(0,y-start,x)
        loo=norm(sums[y-start]-x)
        if mode=="visual":
            if session==0:
                devices=[x.device.index] if x.is_cuda else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(self.seed+3021)
                    self.completion=VisualCompletion(x.shape[-1],mix=c.ENDPOINT_MIX).to(x.device)
                self.completion.fit(x,y,raw,t0,c.ENDPOINT_BASE_EPOCHS,c.ENDPOINT_EPISODES,c.ENDPOINT_SHOTS,self.seed)
                v0=raw
            else:
                v0=self.completion(raw,t0)
                # Compute leave-one-out completion without query in its centroid.
                loo=torch.cat([self.completion(l,t0[j]) for l,j in zip(loo.split(256),(y-start).split(256))],dim=0)
        else:
            v0=state["image_proto"].float()
            if session and c.VISION_CALIBRATION:
                loo=core.soft_calibration(core.base_vision_prototype.to(loo),loo)
        # Original BiMC normalizes every visual prototype, including the base.
        if session==0:
            loo=norm(sums[y-start]-x)
        old_t=t0.new_empty(0,t0.shape[1]) if session==0 else self.text_bank
        old_v=v0.new_empty(0,v0.shape[1]) if session==0 else self.visual_bank
        if session and c.ENDPOINT_BIDIR:
            probes,py=old_probes(self.means,self.vars,c.ENDPOINT_PROBES,self.seed+10000+session)
        initial=v0 if mode=="visual" else t0
        length=initial.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        initial=norm(initial)
        epochs=c.ENDPOINT_BASE_EPOCHS if session==0 else c.ENDPOINT_INC_EPOCHS
        if epochs<1:
            raise ValueError("Endpoint optimization requires positive epochs")
        with torch.enable_grad():
            delta=nn.Parameter(torch.zeros_like(initial))
            opt=torch.optim.AdamW([delta],lr=c.ENDPOINT_LR)
            for ep in range(epochs):
                totals=[0.,0.,0.,0.,0.]
                for ix in torch.randperm(len(x),device=x.device).split(c.VDT_BATCH_SIZE):
                    updated=norm(initial+delta)*length
                    v=updated if mode=="visual" else v0
                    t=t0 if mode=="visual" else updated
                    all_v=torch.cat((old_v,v),dim=0)
                    all_t=torch.cat((old_t,t),dim=0)
                    weights=norm(self.beta*all_t+(1-self.beta)*all_v)
                    scores=x[ix]@weights.T
                    local=y[ix]-start
                    own_v=loo[ix]
                    if mode=="visual":
                        own_v=norm(norm(own_v)+delta[local])*own_v.norm(dim=-1,keepdim=True)
                    own=norm(self.beta*t[local]+(1-self.beta)*own_v)
                    scores=scores.scatter(1,y[ix,None],(x[ix]*own).sum(-1,keepdim=True))
                    fwd=rev=scores.new_zeros(())
                    if session and c.ENDPOINT_BIDIR:
                        ce,fwd,rev=boundary_terms(scores,y[ix],probes@weights.T,py,start,c.ENDPOINT_MARGIN)
                    else:
                        ce=F.cross_entropy(100*scores,y[ix])
                    anchor=(1-(norm(updated)*initial).sum(-1)).mean()
                    loss=ce+c.ENDPOINT_ANCHOR*anchor+c.ENDPOINT_FWD*fwd+c.ENDPOINT_REV*rev
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    for k,val in enumerate((loss,ce,fwd,rev,anchor)):
                        totals[k]+=val.detach().item()*len(ix)
                print("ENDPOINT_UPDATE session={} epoch={} loss={:.6f} CE={:.6f} fwd={:.6f} rev={:.6f} anchor={:.6f}".format(session,ep+1,*[v/len(x) for v in totals]))
            updated=norm(initial+delta.detach())*length
        v=updated if mode=="visual" else v0
        t=t0 if mode=="visual" else updated
        # Store exactly the precision used by inference, then promote for optimization.
        v=v.to(state["image_proto"]).float()
        t=t.to(state["text_features"]).float()
        self.visual_bank=torch.cat((old_v,v.detach()))
        self.text_bank=torch.cat((old_t,t.detach()))
        self.means=mu if session==0 else torch.cat((self.means,mu))
        self.vars=var if session==0 else torch.cat((self.vars,var))
        state["image_proto"]=v.to(state["image_proto"])
        # Original text-only interpolation already encoded in t0, never applied twice.
        state["text_features"]=t.to(state["text_features"])
        print("ENDPOINT_MEMORY_JSON:"+json.dumps({"session":session,"mode":mode,"old_classes":start,"new_classes":n,"trainable_residual":n*x.shape[-1],"old_probes":start*c.ENDPOINT_PROBES if session and c.ENDPOINT_BIDIR else 0}))
