"""Optional exploratory LP only. Reproduces the search that suggested the certificate.
Use NumPy and SciPy. No floating-point result is needed by verify.py.
Coordinates after exchanging server labels: i,j are switch indicators,
t is the first-stage server XOR. The LP retains temporal marginal constraints.
The split benchmark fixes t=1. Scores here count twice the timely jobs.
"""
from pathlib import Path
from runpy import run_path
from itertools import product
points = run_path(str(Path(__file__).resolve().parents[1]/'r2'/'check.py'))['points']
bits = (0,1)
pairs = list(product(bits,repeat=2))
import numpy as np
from scipy.optimize import linprog
T=np.array([points(x,y,(0,i),(t,t^j),1,3) for x,y,i,j,t in product(pairs,pairs,bits,bits,bits)]).reshape(4,4,2,2,2)
I=np.arange(T.size).reshape(T.shape)
A=[]; b=[]
def add(id1,id2=None):
 z=np.zeros(T.size)
 z[id1]=1
 if id2 is not None: z[id2]=-1
 A.append(z); b.append(int(id2 is None))
for x,y in product(range(4),repeat=2):
 add(I[x,y])
 if y: add(I[x,y,1],I[x,0,1])
 if x: add(I[x,y,:,1],I[0,y,:,1])
 if y%2:
  for i in bits: add(I[x,y,i,:,0],I[x,y-1,i,:,0])
 if x%2:
  for j in bits: add(I[x,y,:,j,0],I[x-1,y,:,j,0])
def test(px,py,show=False):
 w=np.outer(px,py)
 f=T*w[:,:,None,None,None]
 res=linprog(-f.ravel(),A_eq=A,b_eq=b)
 assert res.success
 def best(M):
  return max((sum(M[x,y,i[x],j[y]]*w[x,y] for x,y in product(range(4),repeat=2)),i,j) for i,j in product(list(product(bits,repeat=4)),repeat=2))
 c=best(T[:,:,:,:,1])
 loose=best(T.max(axis=-1))
 if show: print('best split, pointwise t proxy, LP:',c[0],loose[0],-res.fun)
 return -res.fun-c[0]
def wt(s,d,u):
 p=(1+(2*s-1)**d*(1-2*u))/2
 return np.array([p*s,p*(1-s),(1-p)*(1-s),(1-p)*s])

if __name__ == '__main__':
    for s,t in [(.95,.95),(.95,.75),(.75,.75)]:
        for u,v in pairs:
            test(wt(s,1,u),wt(t,1,v),True)
    rays = np.array([[1,0,0,0],[0,0,0,1],[1,0,1,0],[0,1,0,1]])
    print('Unnormalized generator checks')
    for x,y in product(rays, repeat=2):
        test(x,y,True)
    rng = np.random.default_rng(2)
    print('Outside-family diagnostic, not evidence for the model')
    for _ in range(100):
        x,y = rng.dirichlet(np.ones(4),2)
        if test(x,y)>1e-6:
            print('Gap to restricted split strategy only',x,y)
            break
