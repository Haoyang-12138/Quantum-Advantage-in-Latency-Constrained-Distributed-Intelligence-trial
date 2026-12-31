import time
t=time.process_time()
from fractions import Fraction as F
import numpy as np
# rho <= .641 by outward-rounded integer trig components
M=10**6
a,b,c=923880,707107,382683
assert (4*(a-1)**2-2*M*M)**2<2*M**4<(4*(a+1)**2-2*M*M)**2
assert 2*(b-1)**2<M*M<2*(b+1)**2
assert (2*M*M-4*(c+1)**2)**2<2*M**4<(2*M*M-4*(c-1)**2)**2
from itertools import product
from math import isqrt
u=np.array([[M,0],[a,c],[b,b],[c,a],[0,M],[-c,a],[-b,b],[-a,c]],dtype=np.int64)
s=np.array(list(product([-1,1],repeat=8)))@u
rho=F(1+isqrt(int((s*s).sum(1).max())),8*M)+F(2,M)
assert rho<F(641,1000)
# lower envelope h(r) >= q*r^2 + d
q=F(28,100);d=F(425,1000)
assert 1-d-rho**2/(1-q)>0
for r in (F(1),F(3,2)):
    assert 2*(1-rho)*r-q*r*r-d>0
assert (F(1,2)-q)*F(9,4)>=d
lower=2*((1+q)*(1-rho**2)+d)
k=F(int(abs(u[:,0]).sum()),8*M)-F(2,M)
upper=5-4*k-(1-k)**2-F(1,64)
print('rho upper, C lower, Q upper, fractional gap',*[float(i) for i in (rho,lower,upper,1-upper/lower)])
# classical one-sided deferral. B fixed mirrored projection then greedy,
# tie sign opposite A. A optimizes both slots. signs -,+,W.
v=np.arange(16)*np.pi/8
U=np.stack([np.cos(v),np.sin(v)],1)
B=-np.sign(np.cos(v-np.pi/16))[:,None]*U
T=B[:,None,:]+np.where(B@U.T< -1e-10,1,-1)[:,:,None]*U[None,:,:]
# cost indexed A local x,z, B local y,w, A signs i,j
J=np.empty((16,16,16,16,2,2))
for i,l in enumerate([-1,1]):
    V=l*U[:,None,:]+B[None,:,:]
    for j,m in enumerate([-1,1]):
        W=l*U[:,None,None,None,:]+m*U[None,:,None,None,:]+T[None,None,:,:,:]
        J[...,i,j]=(V**2).sum(-1)[:,None,:,None]+(W**2).sum(-1)
D=np.empty((16,16,3,3))
for i,j in product(range(3),repeat=2):
    D[:,:,i,j]=J[:,:,:,:,[i] if i<2 else [0,1],:][...,[j] if j<2 else [0,1]].min((4,5)).mean((2,3))
def cost(fee):
    A=D+fee*(np.arange(3)==2)
    return (A.min(3).mean(1)+fee*(np.arange(3)==2)).min(1).mean()
assert abs(J.min((4,5)).mean()-cost(0))<1e-12
exactk=np.abs(U[:,0]).mean()
target=5-4*exactk-(1-exactk)**2-1/64
for f in [0,.1,.25,.5,.75,1,2,7]:
    print('lambda, feasible C',f,cost(f))
lo,hi=0.,7.
assert cost(lo)<target<cost(hi)
for _ in range(40):
    m=(lo+hi)/2
    if cost(m)<target:lo=m
    else:hi=m
print('restricted crossing',lo,hi,'target',target,'CPU',time.process_time()-t)

# Continuous independent uniform directions, 2/pi in [.6366,.6367].
r=F(6367,10000);k=F(6366,10000)
assert r<rho
L=2*((1+q)*(1-r*r)+d)
H=5-4*k-(1-k)**2
print('continuous bounds',float(L),float(H),float(1-H/L))
print('CPU',time.process_time()-t)
