"""Exploratory follow-up, after frozen primary. One pair in final stage.
Mirror policies: early signs deterministic; at each final local history a
controller may output a deterministic sign or measure a shared singlet.
No memory of prior quantum measurements. Heuristic search of valid protocols.
"""
import json
import time
from itertools import product
from pathlib import Path
import numpy as np
t=time.process_time()
rng=np.random.default_rng(431)
def axes(n):
    a=2*np.pi*np.arange(n)/n
    return np.stack((np.cos(a),np.sin(a)),axis=1)
P=Path(__file__).resolve().parent
main=json.loads((P/'summary.json').read_text())
results=[]
for n in [8,16]:
    u=axes(n)
    p=np.array([-1,1])[None,:,None]*u[:,None,:]
    signs=np.array([-1,1,0]) # 0 means quantum, not omit
    f=p[:,:,None,None,:]+signs[None,None,None,:,None]*u[None,None,:,None,:]
    e=2+2*np.sum(p[:,:,None,None,:]*signs[None,None,None,:,None]*u[None,None,:,None,:],axis=-1)
    # Features selected by x and a (first), y and c (second)
    M=np.einsum('yi,yj->yij',u,u)
    qa=np.array([0,0,1])
    g=M[:,None,:,:]*qa[None,:,None,None]
    idx=np.arange(n)
    def linear_choice(m,R):
        w=e-2*(f@m)-2*np.einsum('ycij,ij->yc',g,R)[None,None,:,:]
        c=w.argmin(3)
        a=w.min(3).mean(2).argmin(1)
        c=c[idx,a,:]
        fs=f[idx[:,None],a[:,None],idx[None,:],c]
        es=e[idx[:,None],a[:,None],idx[None,:],c]
        gs=g[idx[None,:],c]
        m=fs.mean((0,1)); R=gs.mean((0,1)); energy=es.mean()
        return float(2*(energy-m@m-(R*R).sum())),m,R,a,c
    best=None
    for k in range(1000):
        m=rng.uniform(-1.0,1.0,size=2)
        Q=rng.normal(size=(2,2)); R=Q@Q.T
        R*=rng.uniform(0,1)/np.trace(R)
        old=100
        for it in range(60):
            cost,m,R,a,c=linear_choice(m,R)
            assert cost<=old+1e-10
            if old-cost<1e-12:break
            old=cost
        if best is None or cost<best[0]:best=(cost,a.copy(),c.copy())
    cost,a,c=best
    # Direct probability evaluation of the selected strategy. A first sign
    # as selected, B its mirror. Quantum branch uses one singlet, marginal unbiased.
    # No selection on measurement outcomes; all histories counted.
    k=n*n
    G=u[np.tile(idx,n)]
    pa=p[idx,a,:].repeat(n,axis=0)
    cs=signs[c.ravel()]
    q=(cs==0)
    ds=pa+cs[:,None]*G
    # ds is conditional mean; second random vector has length 1 on quantum branch.
    E=(np.sum(ds**2,axis=1)+q).mean()
    direct=2*E-2*np.sum(ds.mean(0)**2)
    direct-=2*np.sum((G@G.T)**2*q[:,None]*q[None,:])/k**2
    assert abs(direct-cost)<1e-11
    classical=next(x for x in main['two_step'] if x['n']==n)
    result=dict(n=n,cost=cost,quantum_fraction=float(q.mean()),classical_lower=classical['C_lower'],classical_upper=classical['C_upper'],first=a.tolist(),second=c.tolist(),separation=bool(cost<classical['C_lower']-1e-8))
    results.append(result)
    print('n',n,'cost',cost,'measure fraction',q.mean(),'C interval',classical['C_lower'],classical['C_upper'],'certified',result['separation'],flush=True)
out=dict(seed=431,restarts=1000,iterations_max=60,results=results,cpu_seconds=time.process_time()-t)
(P/'adaptive.json').write_text(json.dumps(out,indent=2)+'\n')
print('CPU',out['cpu_seconds'])
