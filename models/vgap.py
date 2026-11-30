"""Class-conditioned VGAP-inspired module for frozen OpenAI CLIP.
Reference: https://github.com/burgers0708/BiomedCCPL (VGAP mechanism).
Independent implementation; no dependency on BiomedCLIP or its trainer.
"""
import torch
from torch import nn
import torch.nn.functional as F


@torch.no_grad()
def image_tokens(clip, images, layers=(3,7,11)):
    v=clip.visual
    x=v.conv1(images.to(clip.dtype)).flatten(2).transpose(1,2)
    cls=v.class_embedding.to(x.dtype).view(1,1,-1).expand(len(x),1,-1)
    x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding.to(x.dtype))
    x=x.transpose(0,1)
    patches=[]
    for i,block in enumerate(v.transformer.resblocks):
        x=block(x)
        if i in layers:
            patches.append(x[1:].transpose(0,1).contiguous())
    z=v.ln_post(x[0])@v.proj
    return F.normalize(z.float(),dim=-1),patches


class ClassVGAP(nn.Module):
    def __init__(self,clip,mode='vgap',gamma=.99,prototypes=14,layers=(3,7,11)):
        super().__init__()
        self.mode=mode
        self.gamma=gamma
        self.layers=tuple(layers)
        dw=clip.token_embedding.embedding_dim
        vw=clip.visual.conv1.out_channels
        self.context=nn.Parameter(torch.zeros(4,dw))
        if mode!='prompt':
            self.pool=nn.ModuleList([nn.Sequential(nn.Linear(vw,256,bias=False),
                nn.LayerNorm(256),nn.ReLU(),nn.Linear(256,prototypes,bias=False))
                for _ in layers]) if mode=='vgap' else nn.ModuleList()
            self.attn=nn.ModuleList([nn.MultiheadAttention(dw,8,kdim=vw,vdim=vw,batch_first=True)
                                    for _ in layers])

    def pool_images(self,patches):
        if self.mode=='prompt':
            return []
        result=[]
        for i,x in enumerate(patches):
            x=x.float()
            if self.mode=='vgap':
                w=self.pool[i](x).softmax(dim=1)
                p=w.transpose(1,2)@x
            else:
                p=x.mean(1,keepdim=True)
            result.append(p)
        return result

    def forward(self,clip,tokens,protos=None):
        # Residual shared context on the four existing prompt tokens;
        # preserve original class tokens, positions and EOT.
        x=clip.token_embedding(tokens).to(clip.dtype)
        x=torch.cat((x[:,:1],x[:,1:5]+self.context.to(x.dtype),x[:,5:]),1)
        x=(x+clip.positional_embedding.to(x.dtype)).transpose(0,1)
        eot=tokens.argmax(-1)
        ids=torch.arange(len(tokens),device=tokens.device)
        counter=0
        for i,block in enumerate(clip.transformer.resblocks):
            x=block(x)
            if self.mode!='prompt' and i in self.layers:
                h=x[eot,ids]
                p=protos[counter].float()
                u=self.attn[counter](h.float().unsqueeze(1),p,p,need_weights=False)[0].squeeze(1)
                new=((1-self.gamma)*h.float()+self.gamma*u).to(x.dtype)
                # Out-of-place update; gradients propagate through frozen text blocks.
                mask=F.one_hot(eot,num_classes=x.shape[0]).T.unsqueeze(-1).to(x.dtype)
                x=x+mask*(new-h).unsqueeze(0)
                counter+=1
        h=clip.ln_final(x[eot,ids]).to(clip.dtype)
        return F.normalize((h@clip.text_projection).float(),dim=-1)


class GlobalVisualResidual(nn.Module):
    """V8/V9: final projected visual centroid -> bounded text residual.
    No patch tokens, learned prompt or text transformer update.
    """
    def __init__(self,dim,mode='linear',gamma=.2):
        super().__init__()
        if mode not in ('linear','mlp'):
            raise ValueError(mode)
        self.mode=mode
        self.gamma=gamma
        self.layers=()
        self.net=nn.Linear(dim,dim) if mode=='linear' else nn.Sequential(
            nn.Linear(dim,256),nn.GELU(),nn.Linear(256,dim))
        last=self.net if mode=='linear' else self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self,anchors,visual):
        t=F.normalize(anchors.float(),dim=-1)
        v=F.normalize(visual.float(),dim=-1)
        delta=self.net(v)
        # Bound displacement without removing the residual's direction.
        delta=delta/delta.norm(dim=-1,keepdim=True).clamp_min(1.)
        return F.normalize(t+self.gamma*delta,dim=-1)
