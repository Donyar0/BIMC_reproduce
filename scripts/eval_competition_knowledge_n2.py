"""N2: competition-dependent knowledge utility, independent-selection upper reference.
Frozen CLIP. Hold out train samples of EVERY class before forming banks, including
novel classes: this is an OFFLINE diagnostic, not a legal 5-shot FSCIL algorithm.
All strategies share expert library, selection data and baseline candidates.
No persistent embedding/score cache. Full = all remaining training samples.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_clip_failure import config,features,sample_orders,make_bank,write_csv,DATASETS
from scripts.eval_mentor_extended import groups_and_splits,load_image,summarize
from scripts.eval_knowledge_potential_k0 import descriptions
from datasets.data_manager import DatasetManager
from models.bimc import load_clip_to_cpu

EPS=1e-12
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),EPS)
def avg(x):
    return float(np.mean(x)) if np.size(x) else float('nan')
def atomic(path,rows):
    if rows:
        tmp=path.with_suffix('.tmp.csv');write_csv(tmp,rows);tmp.replace(path)

@torch.inference_mode()
def head_readout(model,inp):
    v=model.visual;z=v.conv1(inp);n,d,h,w=z.shape
    z=z.flatten(2).transpose(1,2)
    z=torch.cat([v.class_embedding.view(1,1,-1).expand(n,1,-1),z],1)
    z=v.ln_pre(z+v.positional_embedding).transpose(0,1)
    heads=[];names=[];blocks=list(v.transformer.resblocks)
    for i,block in enumerate(blocks):
        if i>=len(blocks)-3:
            a=block.attn;H=a.num_heads;dh=d//H
            u=block.ln_1(z).transpose(0,1)
            q,k,val=F.linear(u,a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
            def split(x):return x.reshape(n,-1,H,dh).transpose(1,2)
            q,k,val=map(split,(q,k,val))
            p=(q[:,:,:1]@k.transpose(-1,-2)/dh**.5).softmax(-1)
            ctx=F.normalize((p@val).squeeze(2),dim=-1)
            heads.append(ctx);names.extend(f'head_L{i+1:02d}_H{j+1:02d}' for j in range(H))
        z=block(z)
    raw=v.ln_post(z[0])
    if v.proj is not None:raw=raw@v.proj
    return torch.cat(heads,1).float().cpu().numpy(),F.normalize(raw.float(),dim=-1).cpu().numpy(),names

def extract_heads(model,dm,data,ids,reference,a):
    result=None;names=None
    for start in range(0,len(ids),a.batch):
        chunk=ids[start:start+a.batch]
        inp=torch.stack([dm.test_transform(load_image(data[int(i)])) for i in chunk]).to(a.device)
        z,g,names=head_readout(model,inp)
        if np.min(np.sum(g*reference[chunk],axis=1))<.999:raise RuntimeError('head CLS/cache mismatch')
        if result is None:result=np.empty((len(ids),*z.shape[1:]),np.float32)
        result[start:start+len(chunk)]=z
        if start==0 or start//a.batch%100==0:print('head encoding',min(start+len(chunk),len(ids)),'/',len(ids),flush=True)
    return result,names

def pair_statistics(scores,y,C):
    # scores: J x N x C. A[j,c,k] is symmetric balanced accuracy.
    # Ties receive half credit. P is directional class-side correctness.
    J=len(scores);P=np.empty((J,C,C),np.float32)
    margins=np.empty_like(P)
    for c in range(C):
        z=scores[:,y==c,:]
        if z.shape[1]==0:raise ValueError('empty validation/test class')
        m=z[:,:,c,None]-z
        P[:,c,:]=((m>0)+.5*(m==0)).mean(1)
        margins[:,c,:]=m.mean(1)
    return (P+P.transpose(0,2,1))/2,P,margins

def choose(A,graph):
    # Every strategy optimizes balanced accuracy over SAME close-pair graph.
    # Use deterministic first index to break ties (baseline first).
    J,C,_=A.shape
    global_id=int(A[:,graph].mean(1).argmax())
    denom=graph.sum(1)
    class_id=(np.sum(A*graph[None,:,:],axis=2)/np.maximum(denom,1)[None,:]).argmax(0)
    pair_id=A.argmax(0)
    assert np.array_equal(pair_id,pair_id.T)
    return global_id,class_id,pair_id

def refine_class(scores,y,graph,init,sweeps=2):
    # Strong class-wise control: coordinate ascent on actual balanced
    # pair accuracy of the symmetric average of endpoint-selected experts.
    J,N,C=scores.shape
    edges={};adj=[[] for _ in range(C)]
    for c,k in zip(*np.where(np.triu(graph,1))):
        z=scores[:,y==c,:];m=z[:,:,c]-z[:,:,k]
        zz=scores[:,y==k,:];mm=zz[:,:,k]-zz[:,:,c]
        u=m[:,None,:]+m[None,:,:];v=mm[:,None,:]+mm[None,:,:]
        a=(((u>0)+.5*(u==0)).mean(2)+((v>0)+.5*(v==0)).mean(2))/2
        edges[c,k]=a;adj[c].append(k);adj[k].append(c)
    cl=init.copy()
    for _ in range(sweeps):
        for c in range(C):
            if not adj[c]:continue
            merit=np.zeros(J)
            for k in adj[c]:
                merit+=edges[c,k][:,cl[k]] if c<k else edges[k,c][cl[k],:]
            best=int(merit.argmax())
            if merit[best]>merit[cl[c]]+1e-9:cl[c]=best
    return cl

def class_pair_accuracy(scores,y,cl):
    J,N,C=scores.shape
    Pc=np.empty((C,C),np.float32)
    for c in range(C):
        zz=scores[:,y==c,:]
        one=zz[cl[c],:,c,None]-zz[cl[c]]
        rival_scores=zz[cl,:,np.arange(C)].T
        source_scores=zz[cl,:,c].T
        m=(one+source_scores-rival_scores)/2
        Pc[c]=((m>0)+.5*(m==0)).mean(0)
    return (Pc+Pc.T)/2

def predict(scores,candidates,mode,sel,graph=None):
    # Same candidates for all strategies. All-vs-all mean signed margin;
    # no true class input. Antisymmetric pair margins; ties resolved by
    # original baseline ranking (candidate 0 is baseline top prediction).
    J,N,C=scores.shape;K=candidates.shape[1];n=np.arange(N)
    if mode=='baseline':return candidates[:,0],np.zeros(N,bool)
    if mode=='global':return candidates[n,scores[int(sel),n[:,None],candidates].argmax(1)],np.zeros(N,bool)
    if mode=='uniform':
        s=scores.mean(0);return candidates[n,s[n[:,None],candidates].argmax(1)],np.zeros(N,bool)
    if mode=='class_logits':
        s=scores[sel[candidates],n[:,None],candidates]
        return candidates[n,s.argmax(1)],np.zeros(N,bool)
    vote=np.zeros((N,K),np.float32);wins=np.zeros((N,K),np.int16)
    for i in range(K):
        c=candidates[:,i]
        for j in range(i+1,K):
            k=candidates[:,j]
            if mode=='class':
                e=sel[c];f=sel[k]
                m=((scores[e,n,c]-scores[e,n,k])+(scores[f,n,c]-scores[f,n,k]))/2
            else:
                e=sel[c,k];m=scores[e,n,c]-scores[e,n,k]
            vote[:,i]+=m;vote[:,j]-=m
            wins[:,i]+=m>0;wins[:,j]+=m<0
    # no strict Condorcet winner is a useful diagnostic (includes ties).
    return candidates[n,vote.argmax(1)],~(wins==K-1).any(1)

def run(ds,a):
    cfg=config(ds,a);dm=DatasetManager(cfg);z=features(dm,cfg,a)
    x,ty,q,y,t=[z[k] for k in ('train','train_y','test','test_y','text')]
    assert np.array_equal(ty,dm.train_targets) and np.array_equal(y,dm.test_targets)
    if ds=='miniimagenet':
        def label_order(split):
            with open(Path(dm.root)/'miniimagenet'/'split'/(split+'.csv')) as f:
                rd=csv.reader(f);next(rd);return list(dict.fromkeys(r[1] for r in rd))
        assert label_order('train')==label_order('test')
    C,D=t.shape;B=len(dm.class_index_in_task[0]);device=torch.device(a.device)
    out=Path(a.output)/ds;out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed+220)
    def score(z,b):
        return (torch.as_tensor(z,dtype=torch.float32,device=device)@torch.as_tensor(b,dtype=torch.float32,device=device).T).cpu().numpy()
    rank,groups,rankmask=groups_and_splits(dm,x,ty,q,y,t,B,a,score)
    qi=np.concatenate([rng.choice(np.flatnonzero((y==c)&~rankmask),min(a.image_per_class,np.sum((y==c)&~rankmask)),replace=False) for c in range(C)])
    yy=y[qi];q0=q[qi]
    # Equal held-out count per class. Two selection halves for repeatability.
    nval=min(a.selection_per_class,min(np.sum(ty==c)-5 for c in range(C)))
    if nval<4:raise RuntimeError('not enough independent selection data')
    val_parts=[rng.permutation(np.flatnonzero(ty==c))[:nval] for c in range(C)]
    vi=np.concatenate(val_parts);vy=ty[vi];vx=x[vi]
    left=np.tile(np.arange(nval)<nval//2,C);right=~left
    seeds=list(range(a.seed+3,a.seed+3+a.repeats))
    orders={s:[j[~np.isin(j,val_parts[c])] for c,j in enumerate(sample_orders(ty,C,s))] for s in seeds}
    # Full base and all remaining novel examples are used for full reference.
    # Extract all train heads once per dataset; arrays are RAM-only.
    model=load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(device)
    print(ds,'N2 train/query heads',len(x),len(qi),flush=True)
    hx,names=extract_heads(model,dm,dm.train_data,np.arange(len(x)),x,a)
    hq,_=extract_heads(model,dm,dm.test_data,qi,q,a)
    anchors,di,desc_coverage=descriptions(dm,cfg,model,a)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    if anchors is not None:
        desc=norm(np.stack([anchors[j].mean(0) if len(j) else t[c] for c,j in enumerate(di)]))
    else:desc=None
    hv=hx[vi];base_train=np.flatnonzero((ty<B)&~np.isin(np.arange(len(ty)),vi))
    xx=x[base_train]-x[base_train].mean(0)
    eig,U=np.linalg.eigh(xx.T@xx/max(len(xx)-1,1));U=U[:,::-1].copy()
    bands=np.array_split(np.arange(D),8)
    rows=[];overall=[];pairs=[];selection_rows=[];session_rows=[];manifest=[];type_rows=[]
    def add(exp,var,c,seed,**kw):
        rows.append(dict(experiment=exp,variant=var,class_id=int(c),group=groups.get(int(c),'base'),rank_acc=float(rank[c]),seed=int(seed),**kw))
    for seed in seeds:
        for shot in (5,-1):
            b,picked=make_bank(x,orders[seed],B,cfg.DATASET.NUM_BASE_SHOT,shot)
            for c in range(C):
                assert not np.intersect1d(picked[c],val_parts[c]).size
            Gv=(score(vx,b)+score(vx,t))/2;Gq=(score(q0,b)+score(q0,t))/2
            # Fixed shared score scales from base selection rows/base columns.
            def centered(s):return s-s.mean(1,keepdims=True)
            def scale(s):
                r=s[vy<B,:B];return max(float(np.sqrt(np.mean(centered(r)**2))),1e-6)
            gscale=scale(Gv)
            libv=[centered(Gv)/gscale];libq=[centered(Gq)/gscale];keys=['baseline'];families=['global']
            def record(name,v,qv,family):
                if v.shape!=(len(vy),C) or qv.shape!=(len(yy),C):raise ValueError(name)
                sc=scale(v)
                libv.append(centered(v)/sc);libq.append(centered(qv)/sc);keys.append(name);families.append(family)
                manifest.append(dict(seed=seed,shot=shot,knowledge=name,family=family,scale=sc))
            record('visual',score(vx,b),score(q0,b),'global')
            record('text',score(vx,t),score(q0,t),'global')
            if desc is not None:record('description',score(vx,desc),score(q0,desc),'semantic')
            # Head selection: ONLY base validation, balanced pair performance on
            # nearest base competitors; fixed head count, no test-specific choice.
            base_sim=b[:B]@b[:B].T;np.fill_diagonal(base_sim,-np.inf)
            bn=np.argsort(base_sim,axis=1)[:,-min(10,B-1):]
            head_bank=norm(np.stack([hx[j].mean(0) for j in picked]))
            head_val=[]
            for j,name in enumerate(names):
                s=score(hv[:,j],head_bank[:,j]);head_val.append(s)
            merits=[]
            for j,s in enumerate(head_val):
                A,_,_=pair_statistics(s[vy<B,:B][None],vy[vy<B],B)
                merits.append(float(A[0,np.arange(B)[:,None],bn].mean()))
            chosen=np.argsort(-np.asarray(merits),kind='stable')[:a.head_count]
            for j in chosen:
                record(names[j],head_val[j],score(hq[:,j],head_bank[:,j]),'head')
            # Semantic subspace: final seen texts; no labels needed.
            _,sv,vt=np.linalg.svd(t,full_matrices=False)
            P=vt[:int(np.sum(sv>sv[0]*1e-5))].T
            for inside in (True,False):
                def trans(z):
                    p=(z@P)@P.T;return norm(p if inside else z-p)
                bank=norm(np.stack([trans(x[j]).mean(0) for j in picked]))
                record('semantic_in' if inside else 'semantic_out',score(trans(vx),bank),score(trans(q0),bank),'subspace')
            # ZCA using only base within-class scatter of the actual supports.
            residual=np.concatenate([x[picked[c]]-x[picked[c]].mean(0) for c in range(B)])
            ev,E=np.linalg.eigh(residual.T@residual/max(len(residual)-B,1))
            ev=np.maximum(ev,0);w=(ev+max(.2*ev.mean(),1e-8))**(-.5)
            def zca(z):return norm((z@E)*w)
            bank=norm(np.stack([zca(x[j]).mean(0) for j in picked]))
            record('zca',score(zca(vx),bank),score(zca(q0),bank),'distribution')
            # All eight 64D spectral readouts, normalized projected prototypes.
            # Use two fixed alternatives for each: visual and text fusion.
            band_scores=[]
            for i,idx in enumerate(bands):
                p=U[:,idx];v=norm(vx@p);qv=norm(q0@p)
                bank=norm(np.stack([norm(x[j]@p).mean(0) for j in picked]))
                tt=norm(t@p)
                sv=score(v,bank);sq=score(qv,bank)
                band_scores.append((f'band{i+1}_visual',sv,sq))
                band_scores.append((f'band{i+1}_fusion',(sv+score(v,tt))/2,(sq+score(qv,tt))/2))
            # Match head budget: best spectral variants selected on base only.
            merits=[]
            for name,s,_ in band_scores:
                A,_,_=pair_statistics(s[vy<B,:B][None],vy[vy<B],B)
                merits.append(float(A[0,np.arange(B)[:,None],bn].mean()))
            for j in np.argsort(-np.asarray(merits),kind='stable')[:a.band_count]:
                name,sv,sq=band_scores[j];record(name,sv,sq,'spectrum')
            V=np.stack(libv);Q=np.stack(libq);J=len(keys)
            # Graph uses prototype similarities (no test labels). Same graph
            # across strategies; symmetric union of top-k nearest per class.
            sim=(b@b.T+t@t.T)/2;np.fill_diagonal(sim,-np.inf)
            near=np.argsort(sim,axis=1)[:,-min(a.neighbors,C-1):]
            graph=np.zeros((C,C),bool);graph[np.arange(C)[:,None],near]=True;graph|=graph.T
            iu,iv=np.triu_indices(C,1);edge=graph[iu,iv]
            iu,iv=iu[edge],iv[edge]
            types=np.where(iv<B,'BB',np.where(iu<B,'BN','NN'))
            for mode in ('raw','blend'):
                # Expert library itself is the same for all granularities.
                # blend = fixed 50/50 baseline + one knowledge, no label tuning.
                S=V if mode=='raw' else (V+V[:1])/2
                R=Q if mode=='raw' else (Q+Q[:1])/2
                A,_,_=pair_statistics(S,vy,C)
                Z,Ptest,MT=pair_statistics(R,yy,C)
                A1,_,_=pair_statistics(S[:,left],vy[left],C)
                A2,_,_=pair_statistics(S[:,right],vy[right],C)
                g,cl,pa=choose(A,graph);g1,cl1,pa1=choose(A1,graph);g2,cl2,pa2=choose(A2,graph)
                random_pair=np.random.default_rng(np.random.SeedSequence([seed,shot+2,221])).integers(J,size=(C,C))
                random_pair=np.triu(random_pair,1);random_pair+=random_pair.T
                class_bal=class_pair_accuracy(R,yy,cl)
                refined=refine_class(S,vy,graph,cl)
                refined_bal=class_pair_accuracy(R,yy,refined)
                for c in range(C):
                    neigh=np.flatnonzero(graph[c])
                    selected=pa[c,neigh];valbest=A[selected,c,neigh]
                    add('N2_switch',f'{shot}_{mode}',c,seed,n=len(neigh),
                        distinct_experts=len(np.unique(selected)),switch_rate=1-max(np.bincount(selected,minlength=J))/len(neigh),
                        half_selection_agreement=avg(pa1[c,neigh]==pa2[c,neigh]),
                        pair_test_gain_vs_global=avg(Z[selected,c,neigh]-Z[g,c,neigh]),
                        pair_test_gain_vs_class=avg(Z[selected,c,neigh]-class_bal[c,neigh]),
                        pair_test_gain_vs_refined_class=avg(Z[selected,c,neigh]-refined_bal[c,neigh]),
                        val_pair_gain_vs_global=avg(valbest-A[g,c,neigh]),
                        selection_optimism=avg(valbest-Z[selected,c,neigh]),
                        pair_regret=avg(Z[:,c,neigh].max(0)-Z[selected,c,neigh]))
                for c,k,typ in zip(iu,iv,types):
                    e=int(pa[c,k])
                    selection_rows.append(dict(seed=seed,shot=shot,mode=mode,c=int(c),k=int(k),pair_type=typ,
                        global_expert=keys[g],class_c_expert=keys[cl[c]],class_k_expert=keys[cl[k]],refined_c_expert=keys[refined[c]],refined_k_expert=keys[refined[k]],
                        pair_expert=keys[e],half1=keys[pa1[c,k]],half2=keys[pa2[c,k]],
                        val_pair=float(A[e,c,k]),test_pair=float(Z[e,c,k]),test_global=float(Z[g,c,k]),
                        test_class=float(class_bal[c,k]),test_refined_class=float(refined_bal[c,k]),test_baseline=float(Z[0,c,k]),test_random=float(Z[random_pair[c,k],c,k]),
                        test_oracle=float(Z[:,c,k].max()),test_c_side=float(Ptest[e,c,k]),test_k_side=float(Ptest[e,k,c])))
                    for j,key in enumerate(keys):
                        pairs.append(dict(seed=seed,shot=shot,mode=mode,c=int(c),k=int(k),pair_type=typ,knowledge=key,
                            val_balanced=float(A[j,c,k]),test_balanced=float(Z[j,c,k]),test_c_side=float(Ptest[j,c,k]),
                            test_k_side=float(Ptest[j,k,c]),test_c_margin=float(MT[j,c,k]),test_k_margin=float(MT[j,k,c])))
                for typ in ('ALL','BB','BN','NN'):
                    sel=(types==typ) if typ!='ALL' else np.ones(len(types),bool)
                    c=iu[sel];k=iv[sel]
                    if not len(c):continue
                    ee=pa[c,k]
                    type_rows.append(dict(seed=seed,shot=shot,mode=mode,pair_type=typ,n_pairs=len(c),
                        baseline=avg(Z[0,c,k]),global_pair=avg(Z[g,c,k]),class_pair=avg(class_bal[c,k]),
                        refined_class=avg(refined_bal[c,k]),pair=avg(Z[ee,c,k]),random_pair=avg(Z[random_pair[c,k],c,k]),
                        test_oracle=avg(Z[:,c,k].max(0)),selection_agreement=avg(pa1[c,k]==pa2[c,k]),
                        selection_pair=avg(A[ee,c,k])))
                # Candidate-blind evaluation on final AND all prefix sessions.
                # Expert selection in each session is repeated using seen-only
                # graph and selection scores; readout bases still final-seen,
                # so prefixes are explicitly offline candidate expansion.
                for session,task in enumerate(dm.class_index_in_task):
                    end=int(task[-1])+1;mask=yy<end
                    yy0=yy[mask];RR=R[:,mask,:end]
                    # Same final knowledge bank; no test labels choose experts.
                    ns=np.argsort(sim[:end,:end],axis=1)[:,-min(a.neighbors,end-1):]
                    sg=np.zeros((end,end),bool);sg[np.arange(end)[:,None],ns]=True;sg|=sg.T
                    gg,cc,pp=choose(A[:,:end,:end],sg)
                    # Strong global validation accuracy control, different from
                    # balanced pair objective; selection data only.
                    vm=vy<end
                    rc=refined if end==C else refine_class(S[:,vm,:end],vy[vm],sg,cc)
                    for K in sorted(set([min(a.topk,end),min(3,end)])):
                        cand=np.argsort(-Gq[mask,:end],axis=1,kind='stable')[:,:K]
                        base=cand[:,0];good=base==yy0
                        vcand=np.argsort(-Gv[vm,:end],axis=1,kind='stable')[:,:K]
                        gm=int(np.argmax([avg(predict(S[:,vm,:end],vcand,'global',j)[0]==vy[vm]) for j in range(J)]))
                        coverage=np.any(cand==yy0[:,None],axis=1)
                        methods=[('baseline','baseline',None),('global_pair','global',gg),('global_acc','global',gm),
                            ('uniform','uniform',None),('class','class',cc),('refined_class','class',rc),('class_logits','class_logits',cc),
                            ('pair','pair',pp),('random_pair','pair',random_pair[:end,:end])]
                        for method,kind,sel in methods:
                            pred,cycle=predict(RR,cand,kind,sel)
                            ok=pred==yy0;ba=avg(ok[yy0<B]);na=avg(ok[yy0>=B])
                            session_rows.append(dict(seed=seed,shot=shot,mode=mode,session=session,K=K,method=method,
                                acc=avg(ok),base_acc=ba,novel_acc=na,harmonic=2*ba*na/max(ba+na,EPS),
                                candidate_coverage=avg(coverage),rescue=avg(ok[~good]),harm=avg(~ok[good]),
                                novel_to_base=avg(pred[yy0>=B]<B),base_to_novel=avg(pred[yy0<B]>=B),
                                no_condorcet=avg(cycle) if kind in ('class','pair') else np.nan))
                            if session==len(dm.class_index_in_task)-1:
                                overall.append(session_rows[-1].copy())
                                for c in range(C):
                                    use=yy0==c
                                    add('N2_final',f'{shot}_{mode}_K{K}_{method}',c,seed,n=int(use.sum()),acc=avg(ok[use]),
                                        baseline=avg(good[use]),gain=avg(ok[use])-avg(good[use]),
                                        rescue=avg(ok[use&~good]),harm=avg(~ok[use&good]),candidate_coverage=avg(coverage[use]))
                        # Label oracle: any SINGLE library classifier predicts
                        # true class among the same candidate set, not deployable.
                        ex=np.stack([predict(RR,cand,'global',j)[0] for j in range(J)])
                        oracle=np.any(ex==yy0[None,:],axis=0)|good
                        session_rows.append(dict(seed=seed,shot=shot,mode=mode,session=session,K=K,method='label_oracle',
                            acc=avg(oracle),candidate_coverage=avg(coverage),rescue=avg(oracle[~good]),harm=0.))
                print(ds,'N2',seed,shot,mode,'experts',keys,flush=True)
            # Save compact fixed split and selected expert names for reproducibility.
            atomic(out/'class_audit.csv',rows);atomic(out/'overall.csv',overall)
            atomic(out/'pair_selection.csv',selection_rows);atomic(out/'pair_knowledge.csv',pairs)
            atomic(out/'sessions.csv',session_rows);atomic(out/'knowledge_manifest.csv',manifest);atomic(out/'pair_type_summary.csv',type_rows)
    summarize(rows,out)
    atomic(out/'groups.csv',[dict(class_id=c,class_name=dm.class_names[c],group=groups[c],rank_acc=float(rank[c])) for c in range(B,C)])
    (out/'metadata.json').write_text(json.dumps(dict(args=vars(a),selection_count_per_class=nval,selection_train_ids=vi.tolist(),
        audit_test_ids=qi.tolist(),rank_test_ids=np.flatnonzero(rankmask).tolist(),description_coverage=int(desc_coverage),
        notes=['Offline diagnostic: independent novel training labels used for expert selection.',
        'Full-shot means all remaining training samples after selection holdout.',
        'All expert readouts frozen; heads and spectral candidates screened on base selection only.',
        'Final semantic basis and expert pool reused for prefix sessions: static expansion, not legal incremental training.',
        'Pair weights symmetric, mean signed margin aggregation, baseline top-K candidate set.',
        'Refined class control uses coordinate ascent on the actual endpoint-averaged pair margins; global_acc optimizes held-out top-K reranking accuracy.',
        'Label oracle and held-out test pair maximum are diagnostic only.']),indent=2))
    print(ds,'N2 complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=(*DATASETS,'all'),default='all');p.add_argument('--data-root',default=None)
    p.add_argument('--device',default='cuda:0');p.add_argument('--backbone',default='ViT-B/16')
    p.add_argument('--batch',type=int,default=32);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--selection-per-class',type=int,default=12);p.add_argument('--image-per-class',type=int,default=30)
    p.add_argument('--head-count',type=int,default=3);p.add_argument('--band-count',type=int,default=3)
    p.add_argument('--desc-per-class',type=int,default=8);p.add_argument('--neighbors',type=int,default=10);p.add_argument('--topk',type=int,default=5)
    p.add_argument('--cache-dir',default='output/clip_failure_cache');p.add_argument('--rebuild-cache',action='store_true')
    p.add_argument('--output',default='output/competition_knowledge_n2')
    a=p.parse_args()
    if min(a.batch,a.repeats,a.image_per_class,a.neighbors,a.head_count,a.band_count,a.desc_per_class)<1 or a.topk<2 or a.selection_per_class<4:p.error('invalid counts')
    if a.dataset=='all' and a.data_root:p.error('--data-root requires one dataset')
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:run(ds,a)
if __name__=='__main__':main()
