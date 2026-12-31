"""R3. Run with BLAS and OMP threads set to one."""
import time
t=time.process_time()
from itertools import permutations, product
import numpy as np
import scipy
from scipy.optimize import linprog
X=list(product(range(2),repeat=2))
T=[(0,)+x for x in X]
E=list(permutations(range(3),2))
O=list(product(range(2),repeat=3))
# distinct late histories (i,j); early choice may not use j
plans=[]
for A in product(range(2),repeat=4):
 for B in O:
  for C in product(range(2),repeat=6):
   plans.append([sum(B[i]==(A[x]^T[x][i]) and C[h]==(A[x]^T[x][j])
                  for h,(i,j) in enumerate(E)) for x in range(4)])
M=np.unique(plans,axis=0)
print('versions',np.__version__,scipy.__version__,'plans',len(plans),'profiles',len(M))
# Joint conditional probabilities indexed by x,h,a,b,c.
N=4*6*8
I=np.eye(N).reshape(4,6,8,N)
def marginal(x,h,keep):
 return sum(I[x,h,k] for k,o in enumerate(O) if keep(*o))
rows=[]
rhs=[]
def add(row,value=0):
 rows.append(row)
 rhs.append(value)
scores=np.zeros((4,N))
for x in range(4):
 for h,(i,j) in enumerate(E):
  add(I[x,h].sum(0),1)
  scores[x]+=marginal(x,h,lambda a,b,c:b==a^T[x][i] and c==a^T[x][j])
  if h:add(marginal(x,h,lambda a,b,c:a==0)-marginal(x,0,lambda a,b,c:a==0))
  if x:
   for u,v in product(range(2),repeat=2):
    f=lambda a,b,c:b==u and c==v
    add(marginal(x,h,f)-marginal(0,h,f))
  if h%2:
   assert E[h-1][0]==i
   for u,v in product(range(2),repeat=2):
    f=lambda a,b,c:a==u and b==v
    add(marginal(x,h,f)-marginal(x,h-1,f))
def ns(w):
 r=linprog(-np.array(w)@scores,A_eq=rows,b_eq=rhs,method='highs',options={'threads':1})
 assert r.success and abs(r.eqlin.residual).max()<1e-8
 return -r.fun/(6*sum(w))
def values(w):
 count=0
 for i,j in E:
  u=sum(w[x] for x in range(4) if T[x][i]==T[x][j])
  count+=max(u,sum(w)-u)
 return max(M@w),count
for w in [(1,1,1,1),(0,1,1,1),(4,3,2,1)]:
 v,u=values(w)
 z=ns(w)
 print(w,'classical,NS,parity',v/(6*sum(w)),z,u/(6*sum(w)))
 assert v-1e-7<=z*6*sum(w)<=u+1e-7
 if len(set(w))==1: assert v==u==12
gaps=[]
for a in range(11):
 for b in range(11-a):
  for c in range(11-a-b):
   w=(a,b,c,10-a-b-c)
   v,u=values(w)
   gaps.append(u-v)
print('tenths grid, loose, max slack',len(gaps),sum(g>0 for g in gaps),max(gaps)/60)
# Fixed distinct indices, count relative bit patterns by symmetry.
for m in range(2,9):
 for k in range(2,m+1):
  from collections import Counter
  paths=Counter(tuple(x[i]^x[0] for i in range(1,k)) for x in product(range(2),repeat=m))
  assert len(paths)==2**(k-1) and set(paths.values())=={2**(m-k+1)}
print('uniform relative patterns m=2..8 OK, CPU seconds',time.process_time()-t)
# Biased diagnostic: label states by the odd coordinate i.
# Alice signs in original (0,x1,x2) convention absorb global flips.
U=np.array([[1.,0.],[-.5,np.sqrt(3)/2],[-.5,-np.sqrt(3)/2]])
def obs(u):
 return np.array([[u[0],u[1]],[u[1],-u[0]]])
phi=np.array([1.,0.,0.,1.])/np.sqrt(2)
score=0
for i,j in E:
 B=obs(-U[i])
 for k in range(3):
  for a,b in product(range(2),repeat=2):
   if b==(a^(i==k)) and 1-b==(a^(j==k)):
    score+=phi@np.kron(np.eye(2)+(-1)**a*obs(U[k]),np.eye(2)+(-1)**b*B)@phi/72
print('trine direct score',score,'total CPU',time.process_time()-t)
assert abs(score-7/12)<1e-12
