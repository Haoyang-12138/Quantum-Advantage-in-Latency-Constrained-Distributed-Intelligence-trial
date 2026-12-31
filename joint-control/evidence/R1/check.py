"""Pre-specified R1. All values in normalized loss units. Python/NumPy only."""
import time
start=time.process_time()
import json
from itertools import product
from pathlib import Path
import numpy as np
SUMMARY={}
def axes(n):
    a=2*np.pi*np.arange(n)/n
    return np.stack((np.cos(a),np.sin(a)),axis=1)
def exhaustive_sign(n):
    # For n up to 24 use chunks; classical optimum = 2 - 2 max ||mean(sign*u)||².
    u=axes(n)
    best=0.
    for start in range(0,2**n,65536):
        p=np.arange(start,min(start+65536,2**n),dtype=np.int64)[:,None]
        s=2*((p>>np.arange(n))&1)-1
        best=max(best,float(np.sum((s@u/n)**2,axis=1).max()))
    return 2-2*best
def born(n):
    I=np.eye(2); X=np.array([[0.,1.],[1.,0.]]); Z=np.diag([1.,-1.])
    psi=np.array([0.,1.,-1.,0.])/np.sqrt(2)
    u=axes(n)
    E=0.
    for x,y in product(range(n),repeat=2):
        M=u[x,0]*Z+u[x,1]*X; N=u[y,0]*Z+u[y,1]*X
        ps=[]
        for a,b in product((-1,1),repeat=2):
            p=float(psi@np.kron((I+a*M)/2,(I+b*N)/2)@psi)
            ps.append(p)
            E+=p*np.linalg.norm(a*u[x]+b*u[y])**2/n**2
        assert abs(sum(ps)-1)<1e-12 and min(ps)>-1e-12
    return E
one=[]
for n in [4,8,12,16,24]:
    v=exhaustive_sign(n)
    # Unit cosine sum upper attained for nearest sampled half circle, even n.
    expected=2-2*(2/(n*np.sin(np.pi/n)))**2
    assert abs(v-expected)<1e-12
    co=axes(n)@axes(n).T
    one.append(dict(n=n,C=v,Q=float(2-2*np.mean(co**2)),central=float(2-2*np.mean(abs(co)))))
assert abs(born(8)-1)<1e-12
SUMMARY['one_step']=one
SUMMARY['continuous']={'C':2-8/np.pi**2,'Q':1.,'central':2-4/np.pi,'visibility_threshold':8/np.pi**2}
print('One-step exact sign-only finite controls:',one,flush=True)
# Soft deadline (with skipping), optimistic late information + coordination
n=8
D=axes(n)@axes(n).T
a=np.array([-1.,0.,1.])
plans=((np.arange(4**n,dtype=np.int64)[:,None]//4**np.arange(n))%4).astype(np.int8)
pa=(plans==3).mean(1)
lam_list=[0,.125,.25,.375,.5,.75,1.,2.]
soft=[]
for kap in [0,.5,.75,1.,1.25]:
    # base[i,j,A,B]; A/B time-0 choices -1,0,1,W.
    base=np.zeros((n,n,4,4))
    immediate=a*a+kap*(a==0)
    base[:,:,:3,:3]=immediate[:,None]+immediate[None,:]+2*D[:,:,None,None]*a[:,None]*a[None,:]
    # Late actions chosen with both fresh inputs and any immediate commitment.
    base[:,:,3,:3]=base[:,:,:3,:3].min(axis=2)
    base[:,:,:3,3]=base[:,:,:3,:3].min(axis=3)
    base[:,:,3,3]=base[:,:,:3,:3].min(axis=(2,3))
    # For each A map, sum over its x (averaging). B can optimize independently for each y.
    costs=np.zeros((len(plans),n,4))
    for i in range(n):
        # base[i] shape (y,A,B); select per plan
        costs+=base[i].transpose(1,0,2)[plans[:,i]]/n
    def optimum(lam,details=False):
        c=costs.copy()
        c[:,:,3]+=lam
        val=c.min(axis=2).mean(axis=1)+lam*pa
        k=int(val.argmin())
        if not details:return float(val[k])
        B=c[k].argmin(axis=1)
        return dict(cost=float(val[k]),A=plans[k].tolist(),B=B.tolist(),wait_fraction=float((pa[k]+(B==3).mean())/2))
    def no_wait():
        allowed=~(plans==3).any(1)
        return float(costs[allowed,:,:3].min(2).mean(1).min())
    C=no_wait()
    vals=[optimum(lam,True) for lam in lam_list]
    assert all(x['cost']<=C+1e-12 for x in vals)
    assert all(x['cost']<=y['cost']+1e-12 for x,y in zip(vals,vals[1:]))
    L=0.;R=2.
    threshold=None
    if C>1+1e-10 and optimum(R)>1:
        for _ in range(23):
            m=(L+R)/2
            if optimum(m)>1:R=m
            else:L=m
        threshold=[L,R]
    row=dict(kappa=kap,hard=C,values=dict(zip(map(str,lam_list),vals)),threshold=threshold)
    soft.append(row)
    print('soft kappa',kap,'hard',C,'costs',[round(v['cost'],9) for v in vals],'threshold',threshold,flush=True)
    if kap==0:assert C==0
    if kap>=1:assert abs(C-one[1]['C'])<1e-12
SUMMARY['soft']=soft
# Analytic continuous N-node scaling; feasible pair modules, 1 singleton if odd.
multi=[]
for N in [2,3,4,6,8]:
    c=N*(1-4/np.pi**2)
    lb=N/2
    q=(N+N%2)/2
    multi.append(dict(N=N,C=c,Q_lower=lb,pair_witness=q,pairs=N//2))
SUMMARY['multi']=multi
print('multi',multi,flush=True)
# Two-stage classical certificate via minimizing variance; grid upper and nearest-grid lower.
h=.025
center=np.arange(-2,2+h/2,h)
centers=np.stack(np.meshgrid(center,center),axis=-1).reshape(-1,2)
two=[]
for n in [8,16]:
    u=axes(n)
    gmin=1e3; best=None
    for chunk in np.array_split(centers,32):
        p=np.array([-1,1])[None,:,None]*u[:,None,:] # (x,a,2)
        v=p[None,:,:,:]-chunk[:,None,None,:]
        cost=(v*v).sum(-1)+1-2*np.abs(v@u.T).mean(-1)
        g=cost.min(2).mean(1)
        k=g.argmin()
        if g[k]<gmin:
            gmin=float(g[k]);best=chunk[k].copy()
    v=p-best
    cost=(v*v).sum(-1)+1-2*np.abs(v@u.T).mean(-1)
    i=cost.argmin(1)
    first=p[np.arange(n),i]
    bs=-np.where((first-best)@u.T>=0,1,-1)
    S=first[:,None,:]+bs[:,:,None]*u[None,:,:]
    variance=np.mean(np.sum(S*S,axis=-1))-np.sum(S.mean((0,1))**2)
    # 2x local optimum. Numeric padding covers simple round-off at this precision.
    lower=2*(gmin-h*h/2)-1e-10
    upper=2*variance+1e-10
    assert lower<=upper+1e-10 and upper<=2*gmin+1e-9
    k=float(np.abs(u@u[0]).mean())
    qgreedy=4-4*k-(1-k)**2
    # independent check, all first settings and outputs; greedy expectation and residual variance
    eq=0.
    def residual(x,a):
        z=a*u[x]
        w=u@z
        # Tie break independent fair sign. The mean contribution is zero at ties.
        m=z-(np.sign(np.where(np.abs(w)<1e-12,0.,w))[:,None]*u).mean(0)
        e=2-2*np.abs(w).mean()
        return m,e
    for x,y,a,b in product(range(n),range(n),(-1,1),(-1,1)):
        ma,ea=residual(x,a); mb,eb=residual(y,b)
        probability=(1-a*b*(u[x]@u[y]))/4/n**2
        eq+=probability*(ea+eb+2*(ma@mb))
    assert abs(eq-qgreedy)<1e-10
    d=dict(n=n,C_lower=lower,C_upper=upper,center=best.tolist(),quantum_two_pairs=2.,quantum_first_then_greedy=qgreedy)
    two.append(d)
    print('two step',d,flush=True)
SUMMARY['two_step']=two
SUMMARY['cpu_seconds']=time.process_time()-start
SUMMARY['numpy']=np.__version__
Path(__file__).with_name('summary.json').write_text(json.dumps(SUMMARY,indent=2)+'\n')
print('CPU seconds',SUMMARY['cpu_seconds'],flush=True)
