"""Independent integer certificate for the 16-direction post-primary witness."""
import time,json,math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
t=time.process_time()
P=Path(__file__).resolve().parent
# Bracket exact trig values using isqrt, independent of floating trig.
# K-scale interval; first octant components within intervals lo/K .. hi/K.
K=10**12; M=10**6
r=math.isqrt(2*K*K)
def halfroot(l,h):
    return math.isqrt(l*K)//2,(math.isqrt(h*K)+2)//2+1
c=halfroot(2*K+r,2*K+r+1) # cos(pi/8)
s=halfroot(2*K-r-1,2*K-r) # sin(pi/8)
b=(r//2,(r+2)//2+1)      # 1/sqrt(2)
def approx(interval):
    lo,hi=interval
    z=(lo*M+K//2)//K
    assert abs(z*K-lo*M)<=2*K and abs(z*K-hi*M)<=2*K
    return z
q0=np.array([[M,0], [approx(c),approx(s)], [approx(b),approx(b)], [approx(s),approx(c)]],dtype=np.int64)
q=np.concatenate([q0,np.stack((-q0[:,1],q0[:,0]),1),-q0,np.stack((q0[:,1],-q0[:,0]),1)],0)
n=16
# Each unit vector within 3/M in Euclidean norm. A translated two-vector
# residual has perturbation <=6/M. For any center in [-2,2]^2,
# true residual norm <5, hence squared-norm error <61/M.
err=F(61,M)
assert 10*F(6,M)+F(36,M*M)<err
h=25000
grid=np.arange(-2*M,2*M+1,h,dtype=np.int64)
centers=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
u=q[:,None,:]*np.array([-1,1],dtype=np.int64)[None,:,None]
best=None
for chunk in np.array_split(centers,32):
    v=u[None,:,:,:]-chunk[:,None,None,:]
    # exact n * M^2 * cost per history after minimizing sign for each y
    value=n*np.sum(v*v,axis=-1)+np.sum(q*q)-2*np.abs(v@q.T).sum(-1)
    # min over first sign, sum over x
    gs=value.min(2).sum(1)
    nmin=int(gs.min())
    best=nmin if best is None else min(best,nmin)
# Local continuous center min >= exact approximate grid min minus
# uniform residual error minus nearest-grid squared distance h^2/(2M^2).
two_lb=2*(F(best,n*n*M*M)-err-F(h*h,2*M*M))
# Independent single-stage classical lower: max norm sum on rational axes.
p=np.arange(2**n,dtype=np.int64)[:,None]
sign=2*((p>>np.arange(n))&1)-1
v=sign@q
max2=int(np.sum(v*v,axis=1).max())
ceilnorm=math.isqrt(max2)+1
norm_upper=F(ceilnorm,n*M)+F(3,M)
one_lb=2-2*norm_upper**2
# Exact true k=mean |cos| differs from approximate by at most 3/M
# since q[0] is exactly (M,0).
klo=F(int(np.abs(q[:,0]).sum()),n*M)-F(3,M)
# 4-4k-(1-k)^2 decreases on k in [0,1].
q_upper=1+4-4*klo-(1-klo)**2
C_lower=one_lb+two_lb
gap=C_lower-q_upper
assert gap>F(11,100)
out={'grid_min_integer':best,'grid_denominator':n*n*M*M,'one_lb':float(one_lb),'two_lb':float(two_lb),'C_lower':float(C_lower),'Q_upper':float(q_upper),'gap_lower':float(gap),'gap_fraction':str(gap),'cpu_seconds':time.process_time()-t}
(P/'certificate.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
