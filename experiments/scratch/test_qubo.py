import time, numpy as np
from ket.qulib import energy
from qubo_wisard.data import split_encode
from qubo_wisard.wisard import WiSARD, accuracy
from qubo_wisard.qubo import *
(Btr,ytr),(Bva,yva),(Bte,yte)=split_encode("letter",1)
m=WiSARD(20,26,seed=1).fit(Btr,ytr)
rv=m.responses(Bva); rt=m.responses(Bte)
U=utility(rv,yva); rho=redundancy(rv)
c=0; R=16; k=int(0.6*R)
mod=RamSelectionQUBO(U[c],rho[c],k)
t=time.time(); bits,e,_=solve(mod,"exact"); print("exact",bits,bits.sum(),e,time.time()-t)
W=all_bitstrings(R); E=mod.energy(W); print("numpy min",E.min(),W[E.argmin()])
q=mod.ket_qubo()
for s in [0,123,40000,65535]: print(q.evaluate(s), E[s], energy(q,s,R))
h,J,c0=mod.ising(); Z=1-2*W.astype(float)
Ei=c0+Z@h+np.einsum('ni,ij,nj->n',Z,J,Z); print("ising max diff",abs(Ei-E).max())
print("uniqueness gap",np.sort(E)[:3])
print(bits, parallel_tempering(q,R,seed=0))
