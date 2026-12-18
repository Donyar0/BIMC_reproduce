import eval_adgo_directional as m
import numpy as np
for mode in ['uniform','shared','reverse']:
 rows=[]
 for seed in range(20):
    rng=np.random.default_rng(seed)
    c,d=100,128
    a=np.ones(d) if mode=='uniform' else np.repeat([1.35,.42],64)
    b=np.ones(d) if mode=='uniform' else a[::-1]
    centers=rng.normal(size=(c,d))*a
    if mode=='reverse': centers[60:]=centers[60:,::-1].copy()
    def sample(n):
        y=np.repeat(np.arange(c),n)
        noise=rng.normal(size=(len(y),d))*b
        if mode=='reverse':noise[y>=60]=noise[y>=60,::-1].copy()
        return m.unit(centers[y]+2.5*noise),y
    tr,ty=sample(40)
    te,y=sample(20)
    data=dict(train=tr,train_y=ty,test=te,test_y=y,text=m.unit(centers+2*rng.normal(size=centers.shape)))
    rr,_=m.run(data,[60,100],40,seed,mode)
    rows.append([r['acc'] for r in rr[-4:]])
 x=np.array(rows)
 print(mode,x.mean(0), (x[:,2]>x[:,0]).sum())
