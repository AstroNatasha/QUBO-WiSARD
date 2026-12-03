"""Sensitivity of (beta, lambda) and of the redundancy definition (train-LOO stats)."""
import itertools, json, sys, numpy as np, pandas as pd
from qubo_wisard.instance import get_instance
from qubo_wisard.qubo import RamSelectionQUBO, solve, random_mask, topk_utility
rows=[]
for name in ["letter","pendigits","satimage","segment","vehicle","optdigits"]:
    for seed in range(3):
        I=get_instance(name,seed)
        for red in ["cond","pearson"]:
            rho=I.rho if red=="cond" else I.rho_p
            for kappa in [0.8,0.6,0.4]:
                k=max(1,int(np.floor(kappa*I.R)))
                for beta,lam in itertools.product([0,0.25,0.5,1,2],[0.25,0.5,1,2]):
                    if red=="pearson" and beta==0: continue
                    M=np.array([solve(RamSelectionQUBO(I.U[c],rho[c],k,beta=beta,lam=lam),"pt",seed=seed)[0] for c in range(I.C)])
                    rng=np.random.default_rng(0)
                    kk=[max(1,int(M[c].sum())) for c in range(I.C)]
                    rnd=np.mean([I.acc(np.array([random_mask(I.R,kk[c],rng) for c in range(I.C)])) for _ in range(10)])
                    top=I.acc(np.array([topk_utility(I.U[c],kk[c]) for c in range(I.C)]))
                    rows.append(dict(ds=name,seed=seed,red=red,kappa=kappa,beta=beta,lam=lam,val=I.acc(M,"val"),test=I.acc(M),rnd=rnd,top=top,card=float(M.mean())))
        print(name,flush=True)
json.dump(rows,open("results/tune.json","w"))
df=pd.DataFrame(rows); df["g_rnd"]=df.test-df.rnd; df["g_top"]=df.test-df.top
pd.set_option("display.width",250)
for red in ["cond","pearson"]:
    print(red); print(df[df.red==red].groupby(["beta","lam"])[["val","test","g_rnd","g_top","card"]].mean().unstack("lam").round(4).to_string())
print(df[(df.lam==1)].groupby(["red","beta","ds"])["g_top"].mean().unstack("ds").round(4).to_string())
