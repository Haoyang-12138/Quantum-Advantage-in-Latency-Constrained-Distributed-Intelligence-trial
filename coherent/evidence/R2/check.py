import time
start=time.process_time()
import numpy as np
from itertools import product
from math import sqrt
I=np.eye(2)
B=[np.diag([1.,-1.]),np.array([[0.,1.],[1.,0.]])]
A=[(B[0]+s*B[1])/sqrt(2) for s in (1,-1)]
phi=np.array([1.,0.,0.,1.])/sqrt(2)
bits=range(2)
def proj(M,a): return (I+(-1)**a*M)/2
def simulate(mode):
    totals=np.zeros(3)
    for x,y,z in product(bits,repeat=3):
        mass=0
        for a,b,c in product(bits,repeat=3):
            if mode=='weak':
                E=(I+(-1)**b*2/sqrt(5)*B[y])/2
                d,V=np.linalg.eigh(E)
                K=(V*np.sqrt(d))@V.T
                F=K@proj(B[z],c)@K
            else:
                F=proj((3*B[y]+B[1-y])/sqrt(10),b)*(b==c)
            p=phi@np.kron(proj(A[x],a),F)@phi
            assert p>=-1e-13
            mass+=p
            u=(a^b)==x*y
            v=(a^c)==x*z
            totals+=p*np.array([u,v,u and v])/8
        assert abs(mass-1)<1e-12
    return totals
for mode in ['weak','reset']:
    u,v,w=simulate(mode)
    print(mode,u,v,(u+v)/2,w)
    assert abs((u+v)/2-(.5+((1+sqrt(5))/sqrt(2) if mode=='weak' else sqrt(5))/8))<1e-12
    if mode=='reset': assert abs(w-(1.5+sqrt(1.25))/4)<1e-12
slope=4/sqrt(5)-1/sqrt(2)-1.5/sqrt(2.5)
mixed=sqrt(5)+sqrt(.5)+sqrt(2.5)+slope**2*27/32
print('mixed ceiling',.5+mixed/16)
assert mixed<2*(1+sqrt(5))/sqrt(2)
# Exact classical dynamic program. Keep surviving x as a bit mask.
from functools import lru_cache
for D in [1,2,3,4,8,16]:
    def best(a):
        @lru_cache(None)
        def dp(k,m):
            if not k:return m.bit_count()
            return sum(max(dp(k-1,m & sum(1<<x for x in bits if a[x]^b==x*y)) for b in bits) for y in bits)
        return dp(D,3)
    C=max(best(a) for a in product(bits,repeat=2))/2**(D+1)
    r=2**(1-D)
    assert C==(2+r)/4
    print(D,C,(1+r+sqrt(1+r*r))/4)
print(np.__version__,time.process_time()-start,'CPU seconds')
