import sys, time, numpy as np
from qubo_wisard.data import DATASETS, load, split_encode
from qubo_wisard.wisard import WiSARD, accuracy, choose_bleach
for name in (sys.argv[1:] or DATASETS):
    t=time.time(); X,y=load(name)
    (Btr,ytr),(Bva,yva),(Bte,yte)=split_encode(name,0,X,y)
    a=DATASETS[name][3]
    m=WiSARD(a,int(y.max()+1),seed=0).fit(Btr,ytr)
    b,accs=choose_bleach(m,Bva,yva)
    acc=accuracy(m.responses(Bte,b),yte)
    print(f"{name:10s} N={len(X)} F={X.shape[1]} C={y.max()+1} D={Btr.shape[1]} R={m.num_rams} b={b} test={acc:.4f} val={accs[b]:.4f} t={time.time()-t:.1f}s",flush=True)
