import time
start=time.process_time()
from itertools import product,permutations
from fractions import Fraction as F
import numpy as np
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
A=[Z,(-Z+np.sqrt(3)*X)/2,(-Z-np.sqrt(3)*X)/2]
phi=np.eye(2).ravel()/np.sqrt(2)
E=list(permutations(range(3),2))
# Original input convention, absorbing flips into Alice's observable.
T=[(0,0,1),(0,1,0),(0,1,1)]
def bitmeasurement(M,b):return (I+(-1)**b*M)/2
def score(instruments,late):
 total=0
 for row in T:
  flip=int(sum(row)==2)
  h=row.index(1-flip)
  for i,j in E:
   mass=0
   for a,b,c in product(range(2),repeat=3):
    K=instruments[i][b]
    effect=K.conj().T@bitmeasurement(late[i,j,b],c)@K
    prob=(phi@np.kron(bitmeasurement((-1)**flip*A[h],a),effect)@phi).real
    assert prob>=-1e-12
    mass+=prob
    if b==a^row[i] and c==a^row[j]:total+=prob/18
   assert abs(mass-1)<1e-11
 return total
B=range(2)
def root(M):
 d,U=np.linalg.eigh(M)
 return (U*np.sqrt(np.maximum(d,0)))@U.conj().T
for g in [0,.5,.9,1]:
 K=[[root(bitmeasurement(-M*g,b)) for b in B] for M in A]
 w=score(K,{(i,j,b):(-1)**(1-b)*I for i,j in E for b in B})
 print('strength, copy opposite',g,w)
 assert w<=7/12+1e-12
assert abs(w-7/12)<1e-12
C=max(sum(b[i]==a[h]^row[i] and c[q]==a[h]^row[j] for h,row in enumerate(T) for q,(i,j) in enumerate(E)) for a in product(B,repeat=3) for b in product(B,repeat=3) for c in product(B,repeat=6))
assert C==10
print('classical wins/18',C)
print('same branch guaranteed slack',F(1,9)-F(5,9)**2/(4*(F(4,9)+F(3,4))))
rng=np.random.default_rng(127)
mins=[10.,10.]
for d in (2,3,4,7):
 D=np.eye(d)
 def refl():
  U=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))[0]
  return (U*rng.choice([-1,1],d))@U.conj().T
 for trial in range(250):
  M=[refl() for _ in range(3)]
  S=sum(M)
  ys=[]
  for i,j in E:
   L,R,H=M[i],M[j],M[3-i-j]
   J=(R+H)/2
   V=(H-R)/2
   Y=2.75*D+(J-L)@(J-L)/3+S@S/36
   ys.append(Y)
   for b in (-1,1):
    for k,W in enumerate([2*D+b*(J-L),D+b*(J+2*V)]):
     mins[k]=min(mins[k],np.linalg.eigvalsh(Y-W)[0])
  assert np.allclose(sum(ys)/6,3.5*D-S@S/18,atol=1e-11,rtol=0)
print('min slack opposite,same',mins)
assert min(mins)>-1e-11
print('numpy',np.__version__,'CPU seconds',time.process_time()-start)
